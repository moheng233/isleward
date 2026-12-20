use crate::{
    Binding, CompiledDefinition, CompiledUse, ConfigType, Diagnostic, ExportSpec, MechanismSpec,
    ParameterType, Position, Side,
    linker::{DeclarationId, Program},
    values::literal,
};
use isleward_syntax::{Body, Expr, Name, Use};
use std::collections::{BTreeMap, BTreeSet};

const MAX_DEPTH: usize = 64;
pub(crate) const MAX_EXPANSIONS: usize = 16_384;

pub(crate) struct Registry {
    mechanisms: BTreeMap<&'static str, MechanismSpec>,
    outputs: BTreeSet<&'static str>,
}

impl Registry {
    pub fn new(specs: &[MechanismSpec]) -> Result<Self, String> {
        let mut mechanisms = BTreeMap::new();
        let mut outputs = BTreeSet::new();
        for &spec in specs {
            if spec.name.is_empty() || mechanisms.insert(spec.name, spec).is_some() {
                return Err(format!(
                    "invalid or duplicate native mechanism {:?}",
                    spec.name
                ));
            }
            for (kind, names) in [
                (
                    "parameter",
                    spec.parameters
                        .iter()
                        .map(|parameter| parameter.name)
                        .collect::<Vec<_>>(),
                ),
                (
                    "export",
                    spec.exports.iter().map(|export| export.name).collect(),
                ),
                ("provided capability", spec.provides.to_vec()),
                ("required capability", spec.requires.to_vec()),
                ("request", spec.requests.to_vec()),
            ] {
                let mut unique = BTreeSet::new();
                for name in names {
                    if name.is_empty() || !unique.insert(name) {
                        return Err(format!(
                            "invalid or duplicate {kind} {name:?} on native mechanism {}",
                            spec.name
                        ));
                    }
                }
            }
            for export in spec.exports {
                outputs.insert(export.ty);
            }
            for parameter in spec.parameters {
                if let ParameterType::Export { ty, .. } = parameter.ty {
                    outputs.insert(ty);
                }
            }
        }
        Ok(Self {
            mechanisms,
            outputs,
        })
    }

    fn target(
        &self,
        program: &Program<'_>,
        module: usize,
        name: &Name<'_>,
    ) -> Result<Target, Diagnostic> {
        if let Some(id) = program.lookup(module, name.text) {
            return match program.declaration(id).body {
                Body::Behavior { .. } => Ok(Target::Behavior(id)),
                Body::Definition { .. } => Err(program.error(
                    module,
                    name.position,
                    format!("{} is not a behavior", name.text),
                )),
            };
        }
        self.mechanisms
            .get(name.text)
            .copied()
            .map(Target::Native)
            .ok_or_else(|| {
                program.error(
                    module,
                    name.position,
                    format!("unbound behavior {}", name.text),
                )
            })
    }
}

#[derive(Clone, Copy)]
enum Target {
    Native(MechanismSpec),
    Behavior(DeclarationId),
}

pub(crate) fn validate_behaviors(
    program: &Program<'_>,
    registry: &Registry,
    ids: impl IntoIterator<Item = DeclarationId>,
) -> Result<(), Diagnostic> {
    let mut active = BTreeSet::new();
    let mut checked = BTreeSet::new();
    for id in ids {
        validate_behavior(program, registry, id, &mut active, &mut checked)?;
    }
    Ok(())
}

fn validate_behavior(
    program: &Program<'_>,
    registry: &Registry,
    id: DeclarationId,
    active: &mut BTreeSet<DeclarationId>,
    checked: &mut BTreeSet<DeclarationId>,
) -> Result<(), Diagnostic> {
    if checked.contains(&id) {
        return Ok(());
    }
    let declaration = program.declaration(id);
    let Body::Behavior {
        parameters,
        uses,
        exports,
    } = &declaration.body
    else {
        unreachable!()
    };
    let error = |position, message| program.error(id.module, position, message);
    if active.len() >= MAX_DEPTH {
        return Err(error(
            declaration.name.position,
            format!("behavior depth limit exceeded ({MAX_DEPTH})"),
        ));
    }
    if !active.insert(id) {
        return Err(error(
            declaration.name.position,
            format!("recursive behavior {}", declaration.name.text),
        ));
    }
    let mut fields = BTreeMap::new();
    for parameter in parameters {
        let name = &parameter.name;
        if fields.insert(name.text, &parameter.ty).is_some() {
            return Err(error(
                name.position,
                format!("duplicate behavior parameter {}", name.text),
            ));
        }
        if ConfigType::named(parameter.ty.text).is_none()
            && !registry.outputs.contains(parameter.ty.text)
        {
            return Err(error(
                parameter.ty.position,
                format!("unknown parameter type {}", parameter.ty.text),
            ));
        }
    }
    let aliases = aliases(program, id.module, uses, &fields)?;
    let targets = uses
        .iter()
        .map(|usage| registry.target(program, id.module, &usage.target))
        .collect::<Result<Vec<_>, _>>()?;
    let scope = CheckScope {
        program,
        module: id.module,
        fields,
        aliases,
        targets,
    };
    let mut dependencies = vec![Vec::new(); uses.len()];
    for (index, usage) in uses.iter().enumerate() {
        let parameters = match scope.targets[index] {
            Target::Native(spec) => spec.parameters.iter().map(|p| p.name).collect::<Vec<_>>(),
            Target::Behavior(child) => {
                validate_behavior(program, registry, child, active, checked)?;
                let Body::Behavior { parameters, .. } = &program.declaration(child).body else {
                    unreachable!()
                };
                parameters.iter().map(|p| p.name.text).collect()
            }
        };
        check_arguments(program, id.module, usage, parameters)?;
        for (_, expr) in &usage.arguments {
            if let Some(dependency) = scope.reference(expr)? {
                dependencies[index].push(dependency);
            }
        }
    }
    check_dependencies(program, id.module, uses, &dependencies)?;
    let mut names = BTreeSet::new();
    for export in exports {
        if !names.insert(export.name.text) {
            return Err(error(
                export.name.position,
                format!("duplicate behavior export {}", export.name.text),
            ));
        }
        scope.reference(&export.value)?;
        if matches!(export.value, Expr::Literal(_)) {
            return Err(error(
                export.value.position(),
                "behavior exports must refer to a binding".into(),
            ));
        }
    }
    active.remove(&id);
    checked.insert(id);
    Ok(())
}

struct CheckScope<'a, 'p> {
    program: &'p Program<'a>,
    module: usize,
    fields: BTreeMap<&'a str, &'a Name<'a>>,
    aliases: BTreeMap<&'a str, usize>,
    targets: Vec<Target>,
}

impl CheckScope<'_, '_> {
    fn reference(&self, expr: &Expr<'_>) -> Result<Option<usize>, Diagnostic> {
        let error = |position, message| self.program.error(self.module, position, message);
        match expr {
            Expr::Literal(value) if literal(value.text).is_none() => Err(error(
                value.position,
                format!("invalid literal {}", value.text),
            )),
            Expr::Literal(_) => Ok(None),
            Expr::Name(name) if self.fields.contains_key(name.text) => Ok(None),
            Expr::Name(name) => Err(error(
                name.position,
                format!("unbound behavior parameter {}", name.text),
            )),
            Expr::Member(alias, field) => {
                let &index = self.aliases.get(alias.text).ok_or_else(|| {
                    error(alias.position, format!("unbound use alias {}", alias.text))
                })?;
                let visible = match self.targets[index] {
                    Target::Native(spec) => {
                        spec.exports.iter().any(|export| export.name == field.text)
                    }
                    Target::Behavior(id) => {
                        let Body::Behavior { exports, .. } = &self.program.declaration(id).body
                        else {
                            unreachable!()
                        };
                        exports.iter().any(|export| export.name.text == field.text)
                    }
                };
                if !visible {
                    return Err(error(
                        field.position,
                        format!("{} does not export {}", alias.text, field.text),
                    ));
                }
                Ok(Some(index))
            }
        }
    }
}

fn check_dependencies(
    program: &Program<'_>,
    module: usize,
    uses: &[Use<'_>],
    dependencies: &[Vec<usize>],
) -> Result<(), Diagnostic> {
    fn visit(
        program: &Program<'_>,
        module: usize,
        uses: &[Use<'_>],
        dependencies: &[Vec<usize>],
        state: &mut [u8],
        index: usize,
        depth: usize,
    ) -> Result<(), Diagnostic> {
        let usage = &uses[index];
        if depth >= MAX_DEPTH || state[index] == 1 {
            return Err(dependency_error(program, module, usage, depth));
        }
        if state[index] == 2 {
            return Ok(());
        }
        state[index] = 1;
        for &dependency in &dependencies[index] {
            visit(
                program,
                module,
                uses,
                dependencies,
                state,
                dependency,
                depth + 1,
            )?;
        }
        state[index] = 2;
        Ok(())
    }
    let mut state = vec![0; uses.len()];
    for index in 0..uses.len() {
        visit(program, module, uses, dependencies, &mut state, index, 0)?;
    }
    Ok(())
}

fn dependency_error(
    program: &Program<'_>,
    module: usize,
    usage: &Use<'_>,
    depth: usize,
) -> Diagnostic {
    let name = usage.alias.as_ref().unwrap_or(&usage.target);
    let message = if depth >= MAX_DEPTH {
        format!(
            "binding dependency depth limit exceeded ({MAX_DEPTH}) at {}",
            name.text
        )
    } else {
        format!("cyclic use dependency involving {}", name.text)
    };
    program.error(module, name.position, message)
}

fn aliases<'a, V>(
    program: &Program<'_>,
    module: usize,
    uses: &'a [Use<'a>],
    fields: &BTreeMap<&str, V>,
) -> Result<BTreeMap<&'a str, usize>, Diagnostic> {
    let mut result = BTreeMap::new();
    for (index, usage) in uses.iter().enumerate() {
        let Some(alias) = &usage.alias else { continue };
        if fields.contains_key(alias.text) || result.insert(alias.text, index).is_some() {
            return Err(program.error(
                module,
                alias.position,
                format!("duplicate local binding {}", alias.text),
            ));
        }
    }
    Ok(result)
}

fn check_arguments<'a>(
    program: &Program<'_>,
    module: usize,
    usage: &Use<'_>,
    parameters: impl IntoIterator<Item = &'a str>,
) -> Result<(), Diagnostic> {
    let mut needed = parameters.into_iter().collect::<BTreeSet<_>>();
    let mut found = BTreeSet::new();
    for (name, _) in &usage.arguments {
        if !found.insert(name.text) {
            return Err(program.error(
                module,
                name.position,
                format!("duplicate argument {}", name.text),
            ));
        }
        if !needed.remove(name.text) {
            return Err(program.error(
                module,
                name.position,
                format!("unknown argument {} on {}", name.text, usage.target.text),
            ));
        }
    }
    if let Some(missing) = needed.first() {
        return Err(program.error(
            module,
            usage.target.position,
            format!("missing argument {missing} on {}", usage.target.text),
        ));
    }
    Ok(())
}

#[derive(Clone)]
enum Value {
    Scalar {
        binding: Binding,
        ty: ConfigType,
        project: bool,
    },
    Output {
        index: usize,
        spec: &'static ExportSpec,
        origin: &'static str,
        side: Side,
    },
}

impl Value {
    fn bind(self) -> Binding {
        match self {
            Self::Scalar { binding, .. } => binding,
            Self::Output { index, spec, .. } => Binding::Export {
                use_index: index,
                name: spec.name.to_owned(),
            },
        }
    }

    fn allowed(&self, side: Side) -> Result<(), &'static str> {
        match self {
            Self::Scalar { project: false, .. } if side == Side::Render => {
                Err("config is not projected to render; declare it with @project")
            }
            Self::Output {
                side: Side::Render, ..
            } if side == Side::Logic => Err("logic cannot read a render export"),
            Self::Output {
                spec,
                side: Side::Logic,
                ..
            } if side == Side::Render && !spec.project_to_render => {
                Err("logic export is not projected to render")
            }
            _ => Ok(()),
        }
    }

    fn matches(&self, expected: ParameterType) -> Result<(), String> {
        match (self, expected) {
            (Self::Scalar { ty, .. }, ParameterType::Value(expected)) if *ty == expected => Ok(()),
            (Self::Output { spec, origin, .. }, ParameterType::Export { ty, mechanism })
                if spec.ty == ty =>
            {
                match mechanism {
                    Some(required) if *origin != required => {
                        Err(format!("expected export from {required}, found {origin}"))
                    }
                    _ => Ok(()),
                }
            }
            _ => Err(format!("expected {expected:?}, found {}", self.ty())),
        }
    }

    fn ty(&self) -> String {
        match self {
            Self::Scalar { ty, .. } => format!("{ty:?}"),
            Self::Output { spec, .. } => spec.ty.to_owned(),
        }
    }
}

type Outputs<'a> = BTreeMap<&'a str, Value>;

struct Scope<'a> {
    module: usize,
    fields: Outputs<'a>,
    aliases: BTreeMap<&'a str, usize>,
    uses: &'a [Use<'a>],
    active: Vec<bool>,
    resolved: Vec<Option<Outputs<'a>>>,
}

impl<'a> Scope<'a> {
    fn new(
        program: &Program<'_>,
        module: usize,
        fields: Outputs<'a>,
        uses: &'a [Use<'a>],
    ) -> Result<Self, Diagnostic> {
        Ok(Self {
            module,
            aliases: aliases(program, module, uses, &fields)?,
            fields,
            uses,
            active: vec![false; uses.len()],
            resolved: vec![None; uses.len()],
        })
    }
}

struct Origin {
    module: usize,
    position: Position,
    path: String,
    spec: MechanismSpec,
}

struct Plan<'a, 'p> {
    program: &'p Program<'a>,
    registry: &'p Registry,
    budget: &'p mut usize,
    uses: Vec<CompiledUse>,
    origins: Vec<Origin>,
    path: Vec<&'a str>,
}

pub(crate) fn compile_definition(
    program: &Program<'_>,
    registry: &Registry,
    id: DeclarationId,
    budget: &mut usize,
) -> Result<CompiledDefinition, Diagnostic> {
    let declaration = program.declaration(id);
    let Body::Definition { configs, uses } = &declaration.body else {
        unreachable!()
    };
    let error = |position, message| program.error(id.module, position, message);
    let mut config = BTreeMap::new();
    let mut fields = BTreeMap::new();
    for entry in configs {
        let name = &entry.field.name;
        let kind = &entry.field.ty;
        let ty = ConfigType::named(kind.text)
            .ok_or_else(|| error(kind.position, format!("unknown config type {}", kind.text)))?;
        let value = literal(entry.value.text).ok_or_else(|| {
            error(
                entry.value.position,
                format!("invalid literal {}", entry.value.text),
            )
        })?;
        if value.ty() != ty {
            return Err(error(
                entry.value.position,
                format!("expected {ty:?}, found {:?}", value.ty()),
            ));
        }
        if config.insert(name.text.to_owned(), value).is_some() {
            return Err(error(
                name.position,
                format!("duplicate config {}", name.text),
            ));
        }
        fields.insert(
            name.text,
            Value::Scalar {
                binding: Binding::Config(name.text.to_owned()),
                ty,
                project: entry.project,
            },
        );
    }
    let mut scope = Scope::new(program, id.module, fields, uses)?;
    let mut plan = Plan {
        program,
        registry,
        budget,
        uses: Vec::new(),
        origins: Vec::new(),
        path: Vec::new(),
    };
    for index in 0..uses.len() {
        plan.expand(&mut scope, index, Side::Logic, 0)?;
    }
    plan.check_contracts()?;
    Ok(CompiledDefinition {
        name: declaration.name.text.to_owned(),
        config,
        uses: plan.uses,
    })
}

impl<'a> Plan<'a, '_> {
    fn expand(
        &mut self,
        scope: &mut Scope<'a>,
        index: usize,
        parent: Side,
        depth: usize,
    ) -> Result<(), Diagnostic> {
        if scope.resolved[index].is_some() {
            return Ok(());
        }
        let usage = &scope.uses[index];
        if depth >= MAX_DEPTH || scope.active[index] {
            return Err(dependency_error(self.program, scope.module, usage, depth));
        }
        let fail = |message| {
            self.program
                .error(scope.module, usage.target.position, message)
        };
        if *self.budget == 0 {
            return Err(fail(format!(
                "composition expansion budget exceeded ({MAX_EXPANSIONS})"
            )));
        }
        *self.budget -= 1;
        scope.active[index] = true;
        let side = if usage.render { Side::Render } else { parent };
        let target = self
            .registry
            .target(self.program, scope.module, &usage.target)?;
        self.check_use(scope.module, usage, target, side)?;
        let mut args = BTreeMap::new();
        for (name, expr) in &usage.arguments {
            args.insert(name.text, self.value(scope, expr, parent, side, depth + 1)?);
        }
        self.path
            .push(usage.alias.as_ref().unwrap_or(&usage.target).text);
        let outputs = match target {
            Target::Native(spec) => self.native(scope.module, usage, side, args, spec)?,
            Target::Behavior(id) => {
                self.behavior(scope.module, usage, side, args, id, depth + 1)?
            }
        };
        self.path.pop();
        scope.resolved[index] = Some(outputs);
        scope.active[index] = false;
        Ok(())
    }

    fn check_use(
        &self,
        module: usize,
        usage: &Use<'_>,
        target: Target,
        side: Side,
    ) -> Result<(), Diagnostic> {
        let parameters = match target {
            Target::Native(spec) => {
                if spec.side != side {
                    return Err(self.program.error(
                        module,
                        usage.target.position,
                        format!(
                            "native mechanism {} is {:?}, not {side:?}",
                            spec.name, spec.side
                        ),
                    ));
                }
                spec.parameters.iter().map(|p| p.name).collect::<Vec<_>>()
            }
            Target::Behavior(id) => {
                let Body::Behavior { parameters, .. } = &self.program.declaration(id).body else {
                    unreachable!()
                };
                parameters.iter().map(|p| p.name.text).collect()
            }
        };
        check_arguments(self.program, module, usage, parameters)
    }

    fn value(
        &mut self,
        scope: &mut Scope<'a>,
        expr: &Expr<'a>,
        parent: Side,
        side: Side,
        depth: usize,
    ) -> Result<Value, Diagnostic> {
        let module = scope.module;
        let error = |position, message| self.program.error(module, position, message);
        let value = match expr {
            Expr::Literal(name) => {
                let value = literal(name.text).ok_or_else(|| {
                    error(name.position, format!("invalid literal {}", name.text))
                })?;
                Value::Scalar {
                    binding: Binding::Literal(value),
                    ty: value.ty(),
                    project: true,
                }
            }
            Expr::Name(name) => scope
                .fields
                .get(name.text)
                .cloned()
                .ok_or_else(|| error(name.position, format!("unbound value {}", name.text)))?,
            Expr::Member(alias, field) => {
                let &index = scope.aliases.get(alias.text).ok_or_else(|| {
                    error(alias.position, format!("unbound use alias {}", alias.text))
                })?;
                self.expand(scope, index, parent, depth)?;
                scope.resolved[index]
                    .as_ref()
                    .and_then(|values| values.get(field.text))
                    .cloned()
                    .ok_or_else(|| {
                        self.program.error(
                            module,
                            field.position,
                            format!("{} does not export {}", alias.text, field.text),
                        )
                    })?
            }
        };
        value
            .allowed(side)
            .map_err(|message| self.program.error(module, expr.position(), message))?;
        Ok(value)
    }

    fn native(
        &mut self,
        module: usize,
        usage: &Use<'a>,
        side: Side,
        mut args: Outputs<'a>,
        spec: MechanismSpec,
    ) -> Result<Outputs<'a>, Diagnostic> {
        let mut arguments = BTreeMap::new();
        for parameter in spec.parameters {
            let value = args
                .remove(parameter.name)
                .expect("argument names were checked");
            value
                .matches(parameter.ty)
                .map_err(|message| self.argument_error(module, usage, parameter.name, message))?;
            arguments.insert(parameter.name.to_owned(), value.bind());
        }
        let index = self.uses.len();
        self.uses.push(CompiledUse {
            mechanism: spec.name.to_owned(),
            side,
            arguments,
        });
        self.origins.push(Origin {
            module,
            position: usage.target.position,
            path: self.path.join(" -> "),
            spec,
        });
        Ok(spec
            .exports
            .iter()
            .map(|export| {
                (
                    export.name,
                    Value::Output {
                        index,
                        spec: export,
                        origin: spec.name,
                        side,
                    },
                )
            })
            .collect())
    }

    fn behavior(
        &mut self,
        from: usize,
        usage: &Use<'a>,
        side: Side,
        args: Outputs<'a>,
        id: DeclarationId,
        depth: usize,
    ) -> Result<Outputs<'a>, Diagnostic> {
        let Body::Behavior {
            parameters,
            uses,
            exports,
        } = &self.program.declaration(id).body
        else {
            unreachable!()
        };
        for parameter in parameters {
            let value = &args[parameter.name.text];
            let expected = parameter.ty.text;
            let matches = match (ConfigType::named(expected), value) {
                (Some(kind), Value::Scalar { ty, .. }) => kind == *ty,
                (None, Value::Output { spec, .. }) => spec.ty == expected,
                _ => false,
            };
            if !matches {
                return Err(self.argument_error(
                    from,
                    usage,
                    parameter.name.text,
                    format!("expected {expected}, found {}", value.ty()),
                ));
            }
        }
        let mut scope = Scope::new(self.program, id.module, args, uses)?;
        for index in 0..uses.len() {
            self.expand(&mut scope, index, side, depth)?;
        }
        let mut outputs = BTreeMap::new();
        for export in exports {
            outputs.insert(
                export.name.text,
                self.value(&mut scope, &export.value, side, side, depth)?,
            );
        }
        Ok(outputs)
    }

    fn argument_error(
        &self,
        module: usize,
        usage: &Use<'_>,
        name: &str,
        message: String,
    ) -> Diagnostic {
        let position = usage
            .arguments
            .iter()
            .find(|(key, _)| key.text == name)
            .map_or(usage.target.position, |(_, expr)| expr.position());
        self.program.error(
            module,
            position,
            format!("{}.{}: {message}", usage.target.text, name),
        )
    }

    fn check_contracts(&self) -> Result<(), Diagnostic> {
        let mut provides = BTreeMap::new();
        let mut requests = BTreeMap::new();
        for origin in &self.origins {
            for (kind, names, table) in [
                ("public capability", origin.spec.provides, &mut provides),
                ("request handler", origin.spec.requests, &mut requests),
            ] {
                for &name in names {
                    if let Some(first) = table.insert((origin.spec.side, name), origin) {
                        return Err(self.program.error(
                            origin.module,
                            origin.position,
                            format!(
                                "duplicate {kind} {name} on {:?}: {} (earlier at {}) and {}",
                                origin.spec.side,
                                first.path,
                                self.program
                                    .error(first.module, first.position, "first provider"),
                                origin.path
                            ),
                        ));
                    }
                }
            }
        }
        for origin in &self.origins {
            for &capability in origin.spec.requires {
                if !provides.contains_key(&(origin.spec.side, capability)) {
                    return Err(self.program.error(
                        origin.module,
                        origin.position,
                        format!(
                            "unmet {:?} capability requirement {capability} at {}",
                            origin.spec.side, origin.path
                        ),
                    ));
                }
            }
        }
        Ok(())
    }
}
