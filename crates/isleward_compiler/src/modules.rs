use crate::{CompiledContent, Diagnostic, MechanismSpec, Position, linker};
use isleward_syntax::{Module, parse};
use std::{
    collections::BTreeMap,
    fs::{self, File},
    io::Read,
    path::{Component, Path, PathBuf},
};

const MAX_MODULES: usize = 128;
const MAX_SOURCE_BYTES: usize = 128 * 1024;

pub(crate) struct ParsedModule<'a> {
    pub file: &'a Path,
    pub syntax: Module<'a>,
    pub targets: &'a [usize],
}

struct Source {
    file: PathBuf,
    text: String,
    targets: Vec<usize>,
}

pub(crate) fn compile_directory(
    root: &Path,
    mechanisms: &[MechanismSpec],
) -> Result<CompiledContent, Diagnostic> {
    let root = fs::canonicalize(root)
        .map_err(|err| Diagnostic::new(root, Position::START, err.to_string()))?;
    let entry = root.join("lib.isl");
    let absolute = |path: &Path| -> Result<PathBuf, String> {
        let path = fs::canonicalize(path).map_err(|err| format!("{}: {err}", path.display()))?;
        if !path.starts_with(&root) {
            return Err(format!(
                "module path escapes the package root: {}",
                path.display()
            ));
        }
        Ok(path)
    };
    let entry = absolute(&entry).map_err(|err| Diagnostic::new(entry, Position::START, err))?;
    compile_graph(&root, entry, absolute, read_file, mechanisms)
}

fn read_file(file: &Path) -> Result<String, String> {
    let io_error = |err: std::io::Error| err.to_string();
    if !fs::metadata(file).map_err(io_error)?.is_file() {
        return Err("module path is not a regular file".into());
    }
    let mut text = String::new();
    File::open(file)
        .map_err(io_error)?
        .take((MAX_SOURCE_BYTES + 1) as u64)
        .read_to_string(&mut text)
        .map_err(io_error)?;
    Ok(text)
}

pub(crate) fn compile_sources(
    sources: &[(&str, &str)],
    mechanisms: &[MechanismSpec],
) -> Result<CompiledContent, Diagnostic> {
    let mut table = BTreeMap::new();
    for &(path, text) in sources {
        let normalized = relative(Path::new(""), path)
            .map_err(|err| Diagnostic::new(path, Position::START, err))?;
        if table.insert(normalized, text).is_some() {
            return Err(Diagnostic::new(
                path,
                Position::START,
                "duplicate module path",
            ));
        }
    }
    let resolve = |path: &Path| {
        table
            .contains_key(path)
            .then(|| path.to_owned())
            .ok_or_else(|| format!("module does not exist: {}", path.display()))
    };
    let read = |path: &Path| {
        let text = table
            .get(path)
            .ok_or_else(|| "module does not exist".to_owned())?;
        if text.len() > MAX_SOURCE_BYTES {
            return Err(source_limit());
        }
        Ok((*text).to_owned())
    };
    compile_graph(
        Path::new(""),
        PathBuf::from("lib.isl"),
        resolve,
        read,
        mechanisms,
    )
}

fn compile_graph(
    root: &Path,
    entry: PathBuf,
    resolve: impl Fn(&Path) -> Result<PathBuf, String>,
    read: impl Fn(&Path) -> Result<String, String>,
    mechanisms: &[MechanismSpec],
) -> Result<CompiledContent, Diagnostic> {
    let mut pending = vec![(entry.clone(), entry.clone(), Position::START)];
    let mut indices = BTreeMap::from([(entry, 0)]);
    let mut sources = Vec::new();
    while let Some((file, origin, position)) = pending.get(sources.len()).cloned() {
        let text = read(&file).map_err(|err| {
            Diagnostic::new(origin, position, format!("{}: {err}", file.display()))
        })?;
        if text.len() > MAX_SOURCE_BYTES {
            return Err(Diagnostic::new(file, Position::START, source_limit()));
        }
        let mut targets = Vec::new();
        for link in parse(&file, &text)?.links {
            let path = link.path;
            let fail = |message| Diagnostic::new(&file, path.position, message);
            if !path.text.starts_with("./") && !path.text.starts_with("../") {
                return Err(fail(
                    "expected a relative module path starting with ./ or ../".into(),
                ));
            }
            let relative_file = file
                .strip_prefix(root)
                .expect("resolved path is contained in root");
            let folder = relative_file.parent().unwrap_or_else(|| Path::new(""));
            let target = relative(folder, path.text).map_err(fail)?;
            let target = resolve(&root.join(target)).map_err(fail)?;
            if let Some(&index) = indices.get(&target) {
                targets.push(index);
                continue;
            }
            let index = pending.len();
            if index >= MAX_MODULES {
                return Err(fail(format!("module limit exceeded ({MAX_MODULES})")));
            }
            indices.insert(target.clone(), index);
            targets.push(index);
            pending.push((target, file.clone(), path.position));
        }
        sources.push(Source {
            file,
            text,
            targets,
        });
    }
    let modules = sources
        .iter()
        .map(|source| {
            Ok(ParsedModule {
                file: &source.file,
                syntax: parse(&source.file, &source.text)?,
                targets: &source.targets,
            })
        })
        .collect::<Result<Vec<_>, Diagnostic>>()?;
    linker::compile(&modules, mechanisms)
}

fn source_limit() -> String {
    format!("source file limit exceeded ({MAX_SOURCE_BYTES} bytes)")
}

fn relative(folder: &Path, path: &str) -> Result<PathBuf, String> {
    if path.contains(['\\', '\0', ':']) {
        return Err("invalid module path".into());
    }
    if matches!(path.rsplit('/').next(), Some("" | "." | "..") | None) {
        return Err("expected a module file name".into());
    }
    let mut target = folder.to_owned();
    for component in Path::new(path).components() {
        match component {
            Component::Normal(name) => target.push(name),
            Component::CurDir => (),
            Component::ParentDir if target.pop() => (),
            Component::ParentDir => return Err("module path escapes the package root".into()),
            _ => return Err("expected a package-relative module path".into()),
        }
    }
    match target.extension() {
        None => {
            target.set_extension("isl");
        }
        Some(ext) if ext == "isl" => (),
        _ => return Err("module path must refer to an .isl file".into()),
    }
    Ok(target)
}
