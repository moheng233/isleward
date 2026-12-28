// Adapted by Isleward from Rapier b0f27467, src/data/union_find.rs (Apache-2.0, see LICENSE-RAPIER).
#[derive(Clone, Default)]
pub(crate) struct UnionFind {
    parents: Vec<u32>,
    sizes: Vec<u32>,
}

impl UnionFind {
    pub fn reset(&mut self, len: usize) {
        self.parents.clear();
        self.parents.extend(0..len as u32);
        self.sizes.clear();
        self.sizes.resize(len, 1);
    }

    pub fn find(&mut self, i: u32) -> u32 {
        let mut i = i;
        loop {
            let p = self.parents[i as usize];
            if p == i {
                return i;
            }
            let gp = self.parents[p as usize];
            self.parents[i as usize] = gp;
            i = gp;
        }
    }

    pub fn union(&mut self, a: u32, b: u32) {
        let ra = self.find(a);
        let rb = self.find(b);
        if ra == rb {
            return;
        }
        // Union by size; ties attach `rb` under `ra`.
        let (big, small) = if self.sizes[ra as usize] >= self.sizes[rb as usize] {
            (ra, rb)
        } else {
            (rb, ra)
        };
        self.parents[small as usize] = big;
        self.sizes[big as usize] += self.sizes[small as usize];
    }

    pub fn flatten(&mut self) {
        for i in 0..self.parents.len() as u32 {
            let root = self.find(i);
            self.parents[i as usize] = root;
        }
    }

    pub fn root(&self, i: u32) -> u32 {
        let root = self.parents[i as usize];
        debug_assert_eq!(self.parents[root as usize], root, "not flattened");
        root
    }

    pub fn size(&self, root: u32) -> u32 {
        self.sizes[root as usize]
    }
}
