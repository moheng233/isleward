use crate::{CompiledContent, Diagnostic, MechanismSpec, Position, modules::ParsedModule, plan};
use isleward_syntax::{Body, Declaration, Visibility};
use std::collections::{BTreeMap, BTreeSet};

const MAX_LINK_DEPTH: usize = 64;

#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
pub(crate) struct DeclarationId {
    pub module: usize,
    index: usize,
}

#[derive(Clone, Copy)]
enum Target<'a> {
    Definition(DeclarationId),
    Linked { module: usize, name: &'a str },
}

#[derive(Clone, Copy)]
struct Slot<'a> {
    target: Target<'a>,
    visibility: Visibility,
    position: Position,
    forward: bool,
}

type Symbols<'a> = BTreeMap<&'a str, Vec<Slot<'a>>>;
type Linked<'a> = BTreeMap<(usize, &'a str), DeclarationId>;

pub(crate) struct Program<'a> {
    modules: &'a [ParsedModule<'a>],
    names: Linked<'a>,
}

impl<'a> Program<'a> {
    pub fn lookup(&self, module: usize, name: &str) -> Option<DeclarationId> {
        self.names.get(&(module, name)).copied()
    }

    pub fn declaration(&self, id: DeclarationId) -> &'a Declaration<'a> {
        &self.modules[id.module].syntax.declarations[id.index]
    }

    pub fn error(
        &self,
        module: usize,
        position: Position,
        message: impl Into<String>,
    ) -> Diagnostic {
        Diagnostic::new(self.modules[module].file, position, message)
    }
}

pub(crate) fn compile(
    modules: &[ParsedModule<'_>],
    specs: &[MechanismSpec],
) -> Result<CompiledContent, Diagnostic> {
    let symbols = collect(modules)?;
    let mut program = Program {
        modules,
        names: BTreeMap::new(),
    };
    let mut active = BTreeSet::new();
    for (module, scope) in symbols.iter().enumerate() {
        for &name in scope.keys() {
            resolve(
                modules,
                &symbols,
                &mut program.names,
                &mut active,
                module,
                name,
            )?;
        }
    }
    let registry =
        plan::Registry::new(specs).map_err(|message| program.error(0, Position::START, message))?;
    plan::validate_behaviors(
        &program,
        &registry,
        modules.iter().enumerate().flat_map(|(module, source)| {
            source
                .syntax
                .declarations
                .iter()
                .enumerate()
                .filter_map(move |(index, declaration)| {
                    matches!(declaration.body, Body::Behavior { .. })
                        .then_some(DeclarationId { module, index })
                })
        }),
    )?;
    let mut definitions = Vec::new();
    let mut indices = BTreeMap::new();
    let mut names = BTreeMap::new();
    let mut budget = plan::MAX_EXPANSIONS;
    for (module, source) in modules.iter().enumerate() {
        for (index, declaration) in source.syntax.declarations.iter().enumerate() {
            let id = DeclarationId { module, index };
            if matches!(declaration.body, Body::Behavior { .. }) {
                continue;
            }
            if let Some(first) = names.insert(declaration.name.text, source.file) {
                return Err(program.error(
                    module,
                    declaration.name.position,
                    format!(
                        "duplicate definition identity {} (first in {})",
                        declaration.name.text,
                        first.display()
                    ),
                ));
            }
            indices.insert(id, definitions.len());
            definitions.push(plan::compile_definition(
                &program,
                &registry,
                id,
                &mut budget,
            )?);
        }
    }
    let exports = symbols[0]
        .iter()
        .filter_map(|(&name, slots)| {
            let visible = slots[0].visibility == Visibility::Public;
            let index = indices.get(&program.names[&(0, name)]);
            index
                .filter(|_| visible)
                .map(|&index| (name.to_owned(), index))
        })
        .collect();
    Ok(CompiledContent {
        definitions,
        exports,
    })
}

fn collect<'a>(modules: &'a [ParsedModule<'a>]) -> Result<Vec<Symbols<'a>>, Diagnostic> {
    modules
        .iter()
        .enumerate()
        .map(|(module, parsed)| {
            let mut scope = BTreeMap::new();
            for (index, declaration) in parsed.syntax.declarations.iter().enumerate() {
                let slot = Slot {
                    target: Target::Definition(DeclarationId { module, index }),
                    visibility: declaration.visibility,
                    position: declaration.name.position,
                    forward: false,
                };
                insert(parsed, &mut scope, declaration.name.text, slot)?;
            }
            for (link, &module) in parsed.syntax.links.iter().zip(parsed.targets) {
                for rename in &link.names {
                    let alias = rename.exposed();
                    let slot = Slot {
                        target: Target::Linked {
                            module,
                            name: rename.original.text,
                        },
                        visibility: if link.export {
                            Visibility::Public
                        } else {
                            Visibility::Private
                        },
                        position: alias.position,
                        forward: link.export,
                    };
                    insert(parsed, &mut scope, alias.text, slot)?;
                }
            }
            Ok(scope)
        })
        .collect()
}

fn insert<'a>(
    parsed: &ParsedModule<'_>,
    scope: &mut Symbols<'a>,
    name: &'a str,
    slot: Slot<'a>,
) -> Result<(), Diagnostic> {
    let entries = scope.entry(name).or_default();
    if let Some(first) = entries.first()
        && (!slot.forward || !first.forward)
    {
        return Err(Diagnostic::new(
            parsed.file,
            slot.position,
            format!(
                "duplicate declaration or link {name} (first at {}:{})",
                first.position.line, first.position.column
            ),
        ));
    }
    entries.push(slot);
    Ok(())
}

fn resolve<'a>(
    modules: &[ParsedModule<'a>],
    symbols: &[Symbols<'a>],
    linked: &mut Linked<'a>,
    active: &mut BTreeSet<(usize, &'a str)>,
    module: usize,
    name: &'a str,
) -> Result<DeclarationId, Diagnostic> {
    let key = (module, name);
    if let Some(&id) = linked.get(&key) {
        return Ok(id);
    }
    let slots = &symbols[module][name];
    let fail = |position, message| Diagnostic::new(modules[module].file, position, message);
    if active.len() >= MAX_LINK_DEPTH {
        return Err(fail(
            slots[0].position,
            format!("module link depth limit exceeded ({MAX_LINK_DEPTH})"),
        ));
    }
    if !active.insert(key) {
        return Err(fail(
            slots[0].position,
            format!("cyclic module forwarding of {name}"),
        ));
    }
    let mut resolved = None;
    for slot in slots {
        let id = match slot.target {
            Target::Definition(id) => id,
            Target::Linked {
                module: target,
                name: original,
            } => {
                let target_slots = symbols[target].get(original).ok_or_else(|| {
                    fail(
                        slot.position,
                        format!("module has no visible declaration named {original}"),
                    )
                })?;
                match target_slots[0].visibility {
                    Visibility::Private => {
                        return Err(fail(
                            slot.position,
                            format!("declaration {original} is not visible outside its file"),
                        ));
                    }
                    Visibility::Internal if slot.forward => {
                        return Err(fail(
                            slot.position,
                            format!("cannot publicly forward internal declaration {original}"),
                        ));
                    }
                    _ => resolve(modules, symbols, linked, active, target, original)?,
                }
            }
        };
        if resolved.replace(id).is_some_and(|previous| previous != id) {
            return Err(fail(
                slot.position,
                format!("conflicting forwarded declarations for {name}"),
            ));
        }
    }
    let id = resolved.expect("a symbol must have at least one slot");
    active.remove(&key);
    linked.insert(key, id);
    Ok(id)
}
