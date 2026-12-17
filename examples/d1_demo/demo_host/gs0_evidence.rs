//! Bounded replay evidence. Collect samples in memory; encode JSONL only on exit.

use std::{
    fmt::{self, Display, Write as _},
    fs::{File, OpenOptions, create_dir_all},
    io::{self, BufWriter, Write},
    path::{Path, PathBuf},
};

use bootstarp_render::{BootError, GameResult};
const EVIDENCE_NAME: &str = "evidence.jsonl";

pub(super) struct SurfaceSample {
    pub size: [u32; 2],
    pub acquire_ns: u128,
    pub present_call_ns: u128,
    pub skipped: u64,
}

/// Shared no-overwrite sink. A frontend supplies its own header and records.
pub(super) struct JsonLines {
    file: Option<(PathBuf, File)>,
    label: &'static str,
}

impl JsonLines {
    pub fn reserve(directory: Option<&Path>, label: &'static str) -> GameResult<Self> {
        let file = if let Some(directory) = directory {
            create_dir_all(directory)?;
            let path = directory.join(EVIDENCE_NAME);
            let file = OpenOptions::new()
                .write(true)
                .create_new(true)
                .open(&path)
                .map_err(|e| {
                    BootError::Generic(format!("{label} evidence {}: {e}", path.display()))
                })?;
            Some((path, file))
        } else {
            None
        };
        Ok(Self { file, label })
    }

    pub fn dump(
        self,
        status: &str,
        records: impl FnOnce(&mut dyn Write) -> io::Result<()>,
    ) -> GameResult {
        let write = |out: &mut dyn Write| -> io::Result<()> {
            records(out)?;
            out.flush()
        };
        match self.file {
            Some((path, file)) => {
                write(&mut BufWriter::new(file)).map_err(|e| {
                    BootError::Generic(format!(
                        "{} write evidence {}: {e}",
                        self.label,
                        path.display()
                    ))
                })?;
                eprintln!("{} {status}: {}", self.label, path.display());
            }
            None => write(&mut BufWriter::new(io::stdout().lock()))?,
        }
        Ok(())
    }
}

pub(super) struct JsonOption<T>(pub Option<T>);

impl<T: Display> Display for JsonOption<T> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match &self.0 {
            Some(value) => value.fmt(f),
            None => f.write_str("null"),
        }
    }
}

pub(super) struct Quoted<'a>(pub &'a str);

impl Display for Quoted<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_char('"')?;
        for ch in self.0.chars() {
            match ch {
                '"' => f.write_str("\\\"")?,
                '\\' => f.write_str("\\\\")?,
                '\u{0}'..='\u{1f}' => write!(f, "\\u{:04x}", ch as u32)?,
                _ => f.write_char(ch)?,
            }
        }
        f.write_char('"')
    }
}
