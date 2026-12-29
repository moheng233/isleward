use std::sync::Arc;

#[cfg(test)]
mod tests;

pub(crate) trait Summary: Sized {
    fn join(left: &Self, right: &Self) -> Self;
    fn weight(&self) -> usize;
}

impl Summary for usize {
    fn join(left: &Self, right: &Self) -> Self {
        left + right
    }
    fn weight(&self) -> usize {
        *self
    }
}

pub(crate) struct Pages<const N: usize, V, S> {
    root: Option<Arc<Page<N, V, S>>>,
}

struct Page<const N: usize, V, S> {
    summary: S,
    kind: Kind<N, V, S>,
}

enum Kind<const N: usize, V, S> {
    Leaf([u8; N], V),
    Branch {
        bit: usize,
        children: [Arc<Page<N, V, S>>; 2],
    },
}

pub(crate) struct Cursor<'a, const N: usize, V, S>(&'a Page<N, V, S>);

pub(crate) enum Node<'a, const N: usize, V, S> {
    Leaf(&'a [u8; N], &'a V),
    Branch(Cursor<'a, N, V, S>, Cursor<'a, N, V, S>),
}

impl<const N: usize, V, S> Copy for Cursor<'_, N, V, S> {}

impl<const N: usize, V, S> Clone for Cursor<'_, N, V, S> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<'a, const N: usize, V, S> Cursor<'a, N, V, S> {
    pub(crate) fn summary(self) -> &'a S {
        &self.0.summary
    }

    pub(crate) fn node(self) -> Node<'a, N, V, S> {
        match &self.0.kind {
            Kind::Leaf(key, value) => Node::Leaf(key, value),
            Kind::Branch { children, .. } => Node::Branch(Self(&children[0]), Self(&children[1])),
        }
    }
}

impl<const N: usize, V, S> Default for Pages<N, V, S> {
    fn default() -> Self {
        Self { root: None }
    }
}

impl<const N: usize, V, S> Clone for Pages<N, V, S> {
    fn clone(&self) -> Self {
        Self {
            root: self.root.clone(),
        }
    }
}

fn side(key: &[u8], bit: usize) -> usize {
    usize::from(key[bit / 8] >> (7 - bit % 8) & 1)
}

// 分叉位只由键集决定，质量矩归并次序不受编辑历史影响。
fn split(a: &[u8], b: &[u8]) -> usize {
    a.iter()
        .zip(b)
        .enumerate()
        .find_map(|(i, (x, y))| (x != y).then(|| i * 8 + (x ^ y).leading_zeros() as usize))
        .unwrap_or(a.len() * 8)
}

impl<const N: usize, V, S: Summary> Page<N, V, S> {
    fn nearest(&self, key: &[u8; N]) -> (&[u8; N], &V) {
        let mut page = self;
        loop {
            match &page.kind {
                Kind::Leaf(k, value) => return (k, value),
                Kind::Branch { bit, children } => page = &children[side(key, *bit)],
            }
        }
    }

    fn join([left, right]: &[Arc<Self>; 2]) -> S {
        let summary = S::join(&left.summary, &right.summary);
        debug_assert_eq!(
            summary.weight(),
            left.summary.weight() + right.summary.weight()
        );
        summary
    }

    fn branch(bit: usize, children: [Arc<Self>; 2]) -> Arc<Self> {
        Arc::new(Self {
            summary: Self::join(&children),
            kind: Kind::Branch { bit, children },
        })
    }

    fn edit_child(page: &mut Arc<Self>, index: usize, edit: impl FnOnce(&mut Arc<Self>)) {
        if let Some(page) = Arc::get_mut(page) {
            let Kind::Branch { children, .. } = &mut page.kind else {
                unreachable!()
            };
            edit(&mut children[index]);
            page.summary = Self::join(children);
            return;
        }
        let Kind::Branch { bit, children } = &page.kind else {
            unreachable!()
        };
        let mut children = children.clone();
        edit(&mut children[index]);
        *page = Self::branch(*bit, children);
    }

    fn insert(page: &mut Arc<Self>, key: &[u8; N], at: usize, leaf: Arc<Self>) {
        if let Kind::Branch { bit, .. } = &page.kind
            && *bit < at
        {
            Self::edit_child(page, side(key, *bit), |child| {
                Self::insert(child, key, at, leaf)
            });
            return;
        }
        if at == N * 8 {
            *page = leaf;
            return;
        }
        let mut children = [leaf, page.clone()];
        children.swap(0, side(key, at));
        *page = Self::branch(at, children);
    }

    fn remove_existing(page: &mut Arc<Self>, key: &[u8; N]) {
        let Kind::Branch { bit, children } = &page.kind else {
            unreachable!()
        };
        let i = side(key, *bit);
        if matches!(children[i].kind, Kind::Leaf(..)) {
            *page = children[1 - i].clone();
            return;
        }
        Self::edit_child(page, i, |child| Self::remove_existing(child, key));
    }
}

impl<const N: usize, V, S: Summary> Pages<N, V, S> {
    pub(crate) fn root(&self) -> Option<Cursor<'_, N, V, S>> {
        self.root.as_deref().map(Cursor)
    }

    pub(crate) fn summary(&self) -> Option<&S> {
        self.root().map(Cursor::summary)
    }

    pub(crate) fn get(&self, key: &[u8; N]) -> Option<&V> {
        let (k, value) = self.root.as_ref()?.nearest(key);
        (key == k).then_some(value)
    }

    fn neighbor(&self, key: &[u8; N], direction: usize) -> Option<(&[u8; N], &V)> {
        let mut page = self.root.as_deref()?;
        let diff = split(key, page.nearest(key).0);
        let mut other = None;
        // 查询键可能落在被压缩的前缀内，分歧位之后的分叉无法用于定位邻居。
        while let Kind::Branch { bit, children } = &page.kind
            && *bit < diff
        {
            let i = side(key, *bit);
            if i != direction {
                other = Some(children[direction].as_ref());
            }
            page = &children[i];
        }
        if diff == N * 8 || side(key, diff) == direction {
            page = other?;
        }
        loop {
            match &page.kind {
                Kind::Leaf(k, value) => return Some((k, value)),
                Kind::Branch { children, .. } => page = &children[1 - direction],
            }
        }
    }

    pub(crate) fn predecessor(&self, key: &[u8; N]) -> Option<(&[u8; N], &V)> {
        self.neighbor(key, 0)
    }

    pub(crate) fn successor(&self, key: &[u8; N]) -> Option<(&[u8; N], &V)> {
        self.neighbor(key, 1)
    }

    pub(crate) fn rank(&self, key: &[u8; N]) -> Option<usize> {
        let mut page = self.root.as_deref()?;
        let mut base = 0;
        loop {
            match &page.kind {
                Kind::Leaf(k, _) => return (key == k).then_some(base),
                Kind::Branch { bit, children } => {
                    let i = side(key, *bit);
                    if i == 1 {
                        base += children[0].summary.weight();
                    }
                    page = &children[i];
                }
            }
        }
    }

    pub(crate) fn select(&self, mut index: usize) -> Option<(&[u8; N], &V, usize)> {
        let mut page = self.root()?;
        if index >= page.summary().weight() {
            return None;
        }
        loop {
            match page.node() {
                Node::Leaf(key, value) => return Some((key, value, index)),
                Node::Branch(left, right) => {
                    let n = left.summary().weight();
                    if index < n {
                        page = left;
                    } else {
                        index -= n;
                        page = right;
                    }
                }
            }
        }
    }

    pub(crate) fn insert(&mut self, key: [u8; N], value: V, summary: S) {
        let leaf = Arc::new(Page {
            summary,
            kind: Kind::Leaf(key, value),
        });
        let Some(root) = &mut self.root else {
            self.root = Some(leaf);
            return;
        };
        let at = split(&key, root.nearest(&key).0);
        Page::insert(root, &key, at, leaf);
    }

    pub(crate) fn remove(&mut self, key: &[u8; N]) -> bool {
        let Some(root) = &mut self.root else {
            return false;
        };
        if key != root.nearest(key).0 {
            return false;
        }
        if matches!(root.kind, Kind::Leaf(..)) {
            self.root = None;
        } else {
            Page::remove_existing(root, key);
        }
        true
    }

    pub(crate) fn iter(&self) -> impl Iterator<Item = (&[u8; N], &V)> {
        let mut pending = Vec::new();
        let mut next = self.root();
        std::iter::from_fn(move || {
            let mut page = next?;
            loop {
                match page.node() {
                    Node::Leaf(key, value) => {
                        next = pending.pop();
                        return Some((key, value));
                    }
                    Node::Branch(left, right) => {
                        pending.push(right);
                        page = left;
                    }
                }
            }
        })
    }
}
