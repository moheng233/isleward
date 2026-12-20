use crate::*;
use std::path::Path;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum Kind {
    Word,
    Literal,
    Quoted,
    Mark(char),
    End,
}

#[derive(Clone, Copy)]
struct Token<'a> {
    kind: Kind,
    text: &'a str,
    position: Position,
}

struct Lexer<'a> {
    rest: &'a str,
    position: Position,
}

impl<'a> Lexer<'a> {
    fn peek(&self) -> Option<char> {
        self.rest.chars().next()
    }

    fn take(&mut self) -> Option<char> {
        let ch = self.peek()?;
        self.rest = &self.rest[ch.len_utf8()..];
        if ch == '\n' {
            self.position.line += 1;
            self.position.column = 1;
        } else {
            self.position.column += 1;
        }
        Some(ch)
    }

    fn take_while(&mut self, predicate: impl Fn(char) -> bool) {
        while self.peek().is_some_and(&predicate) {
            self.take();
        }
    }

    fn next(&mut self, file: &Path) -> Result<Token<'a>, Diagnostic> {
        loop {
            self.take_while(char::is_whitespace);
            if !self.rest.starts_with("//") {
                break;
            }
            self.take_while(|ch| ch != '\n');
        }
        let start = self.rest;
        let position = self.position;
        let kind = match self.take() {
            Some(ch) if ch.is_ascii_alphabetic() || ch == '_' => {
                self.take_while(|ch| ch.is_ascii_alphanumeric() || ch == '_');
                Kind::Word
            }
            Some(ch) if ch.is_ascii_digit() || matches!(ch, '-' | '#') => {
                self.take_while(|ch| ch.is_ascii_alphanumeric() || ch == '.');
                Kind::Literal
            }
            Some('"') => {
                self.take_while(|ch| !matches!(ch, '"' | '\n' | '\r' | '\\' | '\0'));
                if self.take() != Some('"') {
                    return Err(Diagnostic::new(
                        file,
                        position,
                        "expected a quoted module path without escapes",
                    ));
                }
                Kind::Quoted
            }
            Some(ch) if "{}():;=,.@".contains(ch) => Kind::Mark(ch),
            Some(ch) => {
                return Err(Diagnostic::new(
                    file,
                    position,
                    format!("unexpected character {ch:?}"),
                ));
            }
            None => Kind::End,
        };
        let text = &start[..start.len() - self.rest.len()];
        Ok(Token {
            kind,
            text,
            position,
        })
    }
}

pub fn parse<'a>(file: &Path, source: &'a str) -> Result<Module<'a>, Diagnostic> {
    let mut lexer = Lexer {
        rest: source,
        position: Position::START,
    };
    let next = lexer.next(file)?;
    Parser { file, lexer, next }.module()
}

struct Parser<'a, 'f> {
    file: &'f Path,
    lexer: Lexer<'a>,
    next: Token<'a>,
}

impl<'a> Parser<'a, '_> {
    fn bump(&mut self) -> Result<Token<'a>, Diagnostic> {
        let token = self.next;
        self.next = self.lexer.next(self.file)?;
        Ok(token)
    }

    fn expected(&self, what: &str) -> Diagnostic {
        let got = if self.next.kind == Kind::End {
            "end of file"
        } else {
            self.next.text
        };
        Diagnostic::new(
            self.file,
            self.next.position,
            format!("expected {what}, found {got:?}"),
        )
    }

    fn eat(&mut self, text: &str) -> Result<bool, Diagnostic> {
        if self.next.text != text {
            return Ok(false);
        }
        self.bump()?;
        Ok(true)
    }

    fn expect(&mut self, text: &str) -> Result<(), Diagnostic> {
        if !self.eat(text)? {
            return Err(self.expected(text));
        }
        Ok(())
    }

    fn name(&mut self, kind: Kind, what: &str) -> Result<Name<'a>, Diagnostic> {
        if self.next.kind != kind
            || (kind == Kind::Word
                && matches!(
                    self.next.text,
                    "import"
                        | "export"
                        | "as"
                        | "from"
                        | "public"
                        | "internal"
                        | "private"
                        | "define"
                        | "behavior"
                        | "use"
                        | "render"
                        | "config"
                ))
        {
            return Err(self.expected(what));
        }
        let token = self.bump()?;
        let text = if kind == Kind::Quoted {
            &token.text[1..token.text.len() - 1]
        } else {
            token.text
        };
        Ok(Name {
            text,
            position: token.position,
        })
    }

    fn word(&mut self) -> Result<Name<'a>, Diagnostic> {
        self.name(Kind::Word, "an identifier")
    }

    fn module(mut self) -> Result<Module<'a>, Diagnostic> {
        let mut result = Module {
            links: Vec::new(),
            declarations: Vec::new(),
        };
        while self.next.kind != Kind::End {
            match self.next.text {
                "import" | "export" => result.links.push(self.link()?),
                _ => result.declarations.push(self.declaration()?),
            }
        }
        Ok(result)
    }

    fn list<T>(
        &mut self,
        close: &str,
        read: impl Fn(&mut Self) -> Result<T, Diagnostic>,
    ) -> Result<Vec<T>, Diagnostic> {
        let mut items = Vec::new();
        while !self.eat(close)? {
            items.push(read(self)?);
            if !self.eat(",")? {
                self.expect(close)?;
                break;
            }
        }
        Ok(items)
    }

    fn link(&mut self) -> Result<Link<'a>, Diagnostic> {
        let export = self.bump()?.text == "export";
        self.expect("{")?;
        let names = self.list("}", |parser| {
            let original = parser.word()?;
            let alias = parser.alias()?;
            Ok(Rename { original, alias })
        })?;
        if names.is_empty() {
            return Err(self.expected("at least one imported or forwarded name"));
        }
        self.expect("from")?;
        let path = self.name(Kind::Quoted, "a quoted module path")?;
        self.expect(";")?;
        Ok(Link {
            export,
            names,
            path,
        })
    }

    fn alias(&mut self) -> Result<Option<Name<'a>>, Diagnostic> {
        self.eat("as")?.then(|| self.word()).transpose()
    }

    fn declaration(&mut self) -> Result<Declaration<'a>, Diagnostic> {
        let visibility = match self.next.text {
            "internal" => {
                self.bump()?;
                Visibility::Internal
            }
            "private" => {
                self.bump()?;
                Visibility::Private
            }
            _ => {
                self.eat("public")?;
                Visibility::Public
            }
        };
        let behavior = self.eat("behavior")?;
        if !behavior {
            self.expect("define")?;
        }
        let name = self.word()?;
        let body = if behavior {
            self.behavior()?
        } else {
            self.definition()?
        };
        Ok(Declaration {
            name,
            visibility,
            body,
        })
    }

    fn typed_name(&mut self) -> Result<TypedName<'a>, Diagnostic> {
        let name = self.word()?;
        self.expect(":")?;
        Ok(TypedName {
            name,
            ty: self.word()?,
        })
    }

    fn definition(&mut self) -> Result<Body<'a>, Diagnostic> {
        self.expect(":")?;
        self.expect("Part")?;
        self.expect("{")?;
        let mut configs = Vec::new();
        let mut uses = Vec::new();
        let mut has_render = false;
        while !self.eat("}")? {
            match self.next.text {
                "config" | "@" => {
                    let project = self.eat("@")?;
                    if project {
                        self.expect("project")?;
                    }
                    self.expect("config")?;
                    let field = self.typed_name()?;
                    self.expect("=")?;
                    let value = self.name(Kind::Literal, "a configuration literal")?;
                    self.expect(";")?;
                    configs.push(Config {
                        field,
                        value,
                        project,
                    });
                }
                "use" => uses.push(self.use_clause(false)?),
                "render" if !has_render => {
                    has_render = true;
                    self.bump()?;
                    self.expect("{")?;
                    while !self.eat("}")? {
                        uses.push(self.use_clause(true)?);
                    }
                }
                _ => return Err(self.expected("config, use, a single render block, or }")),
            }
        }
        Ok(Body::Definition { configs, uses })
    }

    fn behavior(&mut self) -> Result<Body<'a>, Diagnostic> {
        self.expect("(")?;
        let parameters = self.list(")", Self::typed_name)?;
        self.expect("{")?;
        let mut uses = Vec::new();
        let mut exports = Vec::new();
        while !self.eat("}")? {
            if !self.eat("export")? {
                uses.push(self.use_clause(false)?);
                continue;
            }
            let entries = self.list(";", |parser| {
                let value = parser.expr()?;
                parser.expect("as")?;
                let name = parser.word()?;
                Ok(Export { value, name })
            })?;
            if entries.is_empty() {
                return Err(self.expected("at least one behavior export"));
            }
            exports.extend(entries);
        }
        Ok(Body::Behavior {
            parameters,
            uses,
            exports,
        })
    }

    fn use_clause(&mut self, render: bool) -> Result<Use<'a>, Diagnostic> {
        self.expect("use")?;
        let target = self.word()?;
        let arguments = if self.eat("(")? {
            self.list(")", |parser| {
                let name = parser.word()?;
                parser.expect(":")?;
                Ok((name, parser.expr()?))
            })?
        } else {
            Vec::new()
        };
        let alias = self.alias()?;
        self.expect(";")?;
        Ok(Use {
            target,
            arguments,
            alias,
            render,
        })
    }

    fn expr(&mut self) -> Result<Expr<'a>, Diagnostic> {
        if self.next.kind == Kind::Literal {
            return Ok(Expr::Literal(self.name(Kind::Literal, "a literal")?));
        }
        let name = self.word()?;
        if self.eat(".")? {
            return Ok(Expr::Member(name, self.word()?));
        }
        Ok(Expr::Name(name))
    }
}
