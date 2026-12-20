use std::{error::Error, fmt, path::PathBuf};

mod parser;

pub use parser::parse;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct Position {
    pub line: usize,
    pub column: usize,
}

impl Position {
    pub const START: Self = Self { line: 1, column: 1 };
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct Diagnostic {
    pub file: PathBuf,
    pub position: Position,
    pub message: String,
}

impl Diagnostic {
    pub fn new(file: impl Into<PathBuf>, position: Position, message: impl Into<String>) -> Self {
        Self {
            file: file.into(),
            position,
            message: message.into(),
        }
    }
}

impl fmt::Display for Diagnostic {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "{}:{}:{}: {}",
            self.file.display(),
            self.position.line,
            self.position.column,
            self.message
        )
    }
}

impl Error for Diagnostic {}

#[derive(Debug, Eq, PartialEq)]
pub struct Name<'a> {
    pub text: &'a str,
    pub position: Position,
}

#[derive(Debug)]
pub struct Module<'a> {
    pub links: Vec<Link<'a>>,
    pub declarations: Vec<Declaration<'a>>,
}

#[derive(Debug)]
pub struct Link<'a> {
    pub export: bool,
    pub names: Vec<Rename<'a>>,
    pub path: Name<'a>,
}

#[derive(Debug)]
pub struct Rename<'a> {
    pub original: Name<'a>,
    pub alias: Option<Name<'a>>,
}

impl<'a> Rename<'a> {
    pub fn exposed(&self) -> &Name<'a> {
        self.alias.as_ref().unwrap_or(&self.original)
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Visibility {
    Public,
    Internal,
    Private,
}

#[derive(Debug)]
pub struct Declaration<'a> {
    pub name: Name<'a>,
    pub visibility: Visibility,
    pub body: Body<'a>,
}

#[derive(Debug)]
pub enum Body<'a> {
    Definition {
        configs: Vec<Config<'a>>,
        uses: Vec<Use<'a>>,
    },
    Behavior {
        parameters: Vec<TypedName<'a>>,
        uses: Vec<Use<'a>>,
        exports: Vec<Export<'a>>,
    },
}

#[derive(Debug)]
pub struct TypedName<'a> {
    pub name: Name<'a>,
    pub ty: Name<'a>,
}

#[derive(Debug)]
pub struct Config<'a> {
    pub field: TypedName<'a>,
    pub value: Name<'a>,
    pub project: bool,
}

#[derive(Debug)]
pub struct Use<'a> {
    pub target: Name<'a>,
    pub arguments: Vec<(Name<'a>, Expr<'a>)>,
    pub alias: Option<Name<'a>>,
    pub render: bool,
}

#[derive(Debug)]
pub struct Export<'a> {
    pub value: Expr<'a>,
    pub name: Name<'a>,
}

#[derive(Debug)]
pub enum Expr<'a> {
    Literal(Name<'a>),
    Name(Name<'a>),
    Member(Name<'a>, Name<'a>),
}

impl Expr<'_> {
    pub fn position(&self) -> Position {
        match self {
            Self::Literal(name) | Self::Name(name) | Self::Member(name, _) => name.position,
        }
    }
}
