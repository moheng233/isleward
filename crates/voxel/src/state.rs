use core::marker::PhantomData;

use crate::{GeometryId, SHAPE_COUNT};

macro_rules! domain {
    ($name:ident { $first:ident $(, $value:ident)* }) => {
        #[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
        #[repr(u8)]
        pub enum $name { #[default] $first, $($value),* }

        impl $name {
            pub const ALL: [Self; [Self::$first, $(Self::$value),*].len()] =
                [Self::$first, $(Self::$value),*];

            const fn next(self) -> Self {
                Self::ALL[(self as usize + 1) % Self::ALL.len()]
            }
        }
    };
}

domain!(Face {
    NegZ,
    PosZ,
    NegX,
    PosX,
    NegY,
    PosY
});
domain!(Spin {
    Deg0,
    Deg90,
    Deg180,
    Deg270
});

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct Orientation {
    pub base: Face,
    pub spin: Spin,
}

impl Orientation {
    pub const fn rotate(self) -> Self {
        Self {
            spin: self.spin.next(),
            ..self
        }
    }

    pub const fn cycle_base(self) -> Self {
        Self {
            base: self.base.next(),
            ..self
        }
    }

    pub const fn axes(self) -> [[i8; 3]; 3] {
        const X: [i8; 3] = [1, 0, 0];
        const Y: [i8; 3] = [0, 1, 0];
        const Z: [i8; 3] = [0, 0, 1];
        const fn neg([x, y, z]: [i8; 3]) -> [i8; 3] {
            [-x, -y, -z]
        }
        let [u, v, w] = match self.base {
            Face::NegZ => [X, Y, Z],
            Face::PosZ => [X, neg(Y), neg(Z)],
            Face::NegX => [Z, neg(Y), X],
            Face::PosX => [Z, Y, neg(X)],
            Face::NegY => [Z, X, Y],
            Face::PosY => [Z, neg(X), neg(Y)],
        };
        match self.spin {
            Spin::Deg0 => [u, v, w],
            Spin::Deg90 => [v, neg(u), w],
            Spin::Deg180 => [neg(u), neg(v), w],
            Spin::Deg270 => [neg(v), u, w],
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
#[repr(transparent)]
pub struct StateId(u8);

pub trait VoxelKind: Copy {
    type Fields: Copy;
    const KIND: ShapeKind;
}

/// ```compile_fail
/// voxel::Cube::builder().base(voxel::Face::PosX);
/// ```
/// ```compile_fail
/// voxel::Ramp::builder().spin(voxel::Face::NegZ);
/// ```
/// ```compile_fail
/// let _: voxel::State<voxel::Cube> = voxel::Ramp::builder().build();
/// ```
/// ```compile_fail
/// fn incomplete(b: voxel::Builder<voxel::Ramp, (voxel::Missing, voxel::Spin)>) {
///     b.build();
/// }
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[repr(transparent)]
pub struct State<K: VoxelKind>(StateId, PhantomData<K>);

impl<K: VoxelKind> State<K> {
    pub const fn id(self) -> StateId {
        self.0
    }
}

#[derive(Clone, Copy)]
pub struct Missing;

#[derive(Clone, Copy)]
#[must_use]
pub struct Builder<K: VoxelKind, P = <K as VoxelKind>::Fields>(P, PhantomData<K>);

macro_rules! setters {
    ($kind:ident [$($prev:ident)*]) => {};
    ($kind:ident [$($prev:ident)*] $field:ident : $ty:ident, $($next:ident : $rest:ident,)*) => {
        #[allow(non_camel_case_types)]
        impl<$($prev: Copy,)* $field: Copy, $($next: Copy,)*>
            Builder<$kind, ($($prev,)* $field, $($next,)*)>
        {
            pub const fn $field(self, value: $ty) -> Builder<$kind, ($($prev,)* $ty, $($next,)*)> {
                let ($($prev,)* _, $($next,)*) = self.0;
                Builder(($($prev,)* value, $($next,)*), PhantomData)
            }
        }
        setters!($kind [$($prev)* $field] $($next : $rest,)*);
    };
}

macro_rules! voxel_states {
    (@slot $ty:ident = $default:expr) => { $ty };
    (@slot $ty:ident) => { Missing };
    (@init $default:expr) => { $default };
    (@init) => { Missing };
    ($($kind:ident { $($field:ident : $ty:ident $(= $default:expr)?),* $(,)? }),+ $(,)?) => {
        #[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
        #[repr(u8)]
        pub enum ShapeKind { $($kind),+ }

        #[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
        pub enum Properties { $($kind { $($field: $ty),* }),+ }

        pub const STATE_COUNT: usize = 0 $(+ $kind::COUNT)+;
        const _: () = assert!(STATE_COUNT <= u8::MAX as usize, "状态 255 保留");

        impl ShapeKind {
            const fn first(self) -> usize {
                let counts = [$($kind::COUNT),+];
                let mut start = 0;
                let mut i = 0;
                while i < self as usize {
                    start += counts[i];
                    i += 1;
                }
                start
            }
        }

        impl Properties {
            pub const fn kind(self) -> ShapeKind {
                match self { $(Self::$kind { .. } => ShapeKind::$kind),+ }
            }
        }

        $(
            #[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
            pub struct $kind;
            impl VoxelKind for $kind {
                type Fields = ($($ty,)*);
                const KIND: ShapeKind = ShapeKind::$kind;
            }

            impl $kind {
                pub const COUNT: usize = 1 $(* $ty::ALL.len())*;
                const FIRST: usize = Self::KIND.first();
                pub const ALL: [State<Self>; Self::COUNT] = {
                    let mut states = [State(StateId(Self::FIRST as u8), PhantomData); Self::COUNT];
                    let mut code = 1;
                    while code < Self::COUNT {
                        states[code] = State(StateId((Self::FIRST + code) as u8), PhantomData);
                        code += 1;
                    }
                    states
                };

                pub const fn builder() -> Builder<Self, ($(voxel_states!(@slot $ty $(= $default)?),)*)> {
                    Builder(($(voxel_states!(@init $($default)?),)*), PhantomData)
                }
            }

            setters!($kind [] $($field : $ty,)*);
            impl Builder<$kind> {
                pub const fn build(self) -> State<$kind> {
                    let ($($field,)*) = self.0;
                    let code = 0usize;
                    $(let code = code * $ty::ALL.len() + $field as usize;)*
                    State(StateId(($kind::FIRST + code) as u8), PhantomData)
                }
            }
        )+

        const STATE_PROPERTIES: [Properties; STATE_COUNT] = {
            let mut table = [Properties::Air {}; STATE_COUNT];
            $(
                let mut code = 0;
                while code < $kind::COUNT {
                    let stride = $kind::COUNT;
                    $(
                        let stride = stride / $ty::ALL.len();
                        let $field = $ty::ALL[code / stride % $ty::ALL.len()];
                    )*
                    assert!(stride == 1);
                    table[$kind::FIRST + code] = Properties::$kind { $($field),* };
                    code += 1;
                }
            )+
            table
        };
    };
}

voxel_states! {
    Air {},
    Cube {},
    Ramp { base: Face = Face::NegZ, spin: Spin = Spin::Deg0 },
    OuterCorner { base: Face = Face::NegZ, spin: Spin = Spin::Deg0 },
    InnerCorner { base: Face = Face::NegZ, spin: Spin = Spin::Deg0 },
}

impl ShapeKind {
    pub const SOLIDS: [Self; 4] = [Self::Cube, Self::Ramp, Self::OuterCorner, Self::InnerCorner];
}

impl StateId {
    pub const AIR: Self = Air::builder().build().id();
    pub const CUBE: Self = Cube::builder().build().id();

    pub const fn from_u8(id: u8) -> Option<Self> {
        if (id as usize) < STATE_COUNT {
            Some(Self(id))
        } else {
            None
        }
    }

    pub const fn as_u8(self) -> u8 {
        self.0
    }

    pub const fn properties(self) -> Properties {
        STATE_PROPERTIES[self.0 as usize]
    }

    pub const fn kind(self) -> ShapeKind {
        self.properties().kind()
    }

    pub const fn typed<K: VoxelKind>(self) -> Option<State<K>> {
        if self.kind() as u8 == K::KIND as u8 {
            Some(State(self, PhantomData))
        } else {
            None
        }
    }

    pub const fn for_orientation(kind: ShapeKind, Orientation { base, spin }: Orientation) -> Self {
        match kind {
            ShapeKind::Air => Self::AIR,
            ShapeKind::Cube => Self::CUBE,
            ShapeKind::Ramp => Ramp::builder().base(base).spin(spin).build().id(),
            ShapeKind::OuterCorner => OuterCorner::builder().base(base).spin(spin).build().id(),
            ShapeKind::InnerCorner => InnerCorner::builder().base(base).spin(spin).build().id(),
        }
    }

    pub const fn orientation(self) -> Option<Orientation> {
        match self.properties() {
            Properties::Air {} | Properties::Cube {} => None,
            Properties::Ramp { base, spin }
            | Properties::OuterCorner { base, spin }
            | Properties::InnerCorner { base, spin } => Some(Orientation { base, spin }),
        }
    }

    pub const fn geometry(self) -> GeometryId {
        GeometryId::from_u8(STATE_GEOMETRY[self.0 as usize]).unwrap()
    }

    pub const fn canonical(geometry: GeometryId) -> Self {
        CANONICAL[geometry as usize]
    }
}

const fn geometry_index(state: StateId) -> u8 {
    let Some(pose) = state.orientation() else {
        return match state.kind() {
            ShapeKind::Air => GeometryId::Air as u8,
            ShapeKind::Cube => GeometryId::Full as u8,
            _ => panic!("异形缺少朝向"),
        };
    };
    let [x, y, z] = pose.axes();
    if matches!(state.kind(), ShapeKind::Ramp) {
        // 斜坡由单个半空间决定，交换低侧与上轴不改变几何。
        let [a, b, c] = [x[0] + z[0], x[1] + z[1], x[2] + z[2]];
        return if c == 0 {
            26 + (a < 0) as u8 + 2 * (b < 0) as u8
        } else {
            2 + 4 * (c < 0) as u8 + 2 * (a == 0) as u8 + (a + b < 0) as u8
        };
    }
    let inner = matches!(state.kind(), ShapeKind::InnerCorner) as u8;
    if z[2] != 0 {
        let signs = (x[0] + y[0] < 0) as u8 + 2 * (x[1] + y[1] < 0) as u8;
        return 10 + inner * 8 + 4 * (z[2] < 0) as u8 + signs;
    }
    30 + inner * 16 + 4 * (pose.base as u8 - Face::NegX as u8) + pose.spin as u8
}

pub const STATE_GEOMETRY: [u8; STATE_COUNT] = {
    let mut table = [0; STATE_COUNT];
    let mut i = 0;
    while i < STATE_COUNT {
        table[i] = geometry_index(StateId(i as u8));
        assert!((table[i] as usize) < SHAPE_COUNT);
        i += 1;
    }
    table
};

const CANONICAL: [StateId; SHAPE_COUNT] = {
    let mut table = [StateId::AIR; SHAPE_COUNT];
    let mut i = STATE_COUNT;
    while i > 0 {
        i -= 1;
        table[STATE_GEOMETRY[i] as usize] = StateId(i as u8);
    }
    while i < SHAPE_COUNT {
        assert!(table[i].geometry() as usize == i);
        i += 1;
    }
    table
};

pub const fn geometry_frame(shape: GeometryId) -> Orientation {
    match StateId::canonical(shape).orientation() {
        Some(pose) => pose,
        None => Orientation {
            base: Face::NegZ,
            spin: Spin::Deg0,
        },
    }
}

pub const fn geometry_kind(shape: GeometryId) -> ShapeKind {
    StateId::canonical(shape).kind()
}

#[cfg(test)]
mod tests {
    use super::*;
    use glam::IVec3;
    use std::collections::HashSet;

    #[test]
    fn const_builders_keep_shape_and_property_types() {
        const SIDE: State<Ramp> = Ramp::builder().spin(Spin::Deg90).base(Face::PosX).build();
        const PENDING: Builder<Ramp, (voxel_states!(@slot Face), Spin)> =
            Builder((voxel_states!(@init), Spin::Deg0), PhantomData);
        const COMPLETE: State<Ramp> = PENDING.base(Face::PosX).spin(Spin::Deg90).build();
        assert_eq!(SIDE, COMPLETE);
        assert_eq!(size_of::<State<Ramp>>(), 1);
        assert_eq!(size_of::<State<Cube>>(), 1);
        assert_eq!(SIDE.id().typed::<Ramp>(), Some(SIDE));
        assert!(SIDE.id().typed::<OuterCorner>().is_none());
        assert_eq!(
            SIDE.id().properties(),
            Properties::Ramp {
                base: Face::PosX,
                spin: Spin::Deg90
            }
        );
        assert_eq!(
            Ramp::builder().build().id().orientation(),
            Some(Orientation::default())
        );
        assert_eq!(Cube::builder().build().id().orientation(), None);
    }

    #[test]
    fn typed_ranges_partition_the_registry_in_property_order() {
        let ids = Air::ALL
            .map(State::id)
            .into_iter()
            .chain(Cube::ALL.map(State::id))
            .chain(Ramp::ALL.map(State::id))
            .chain(OuterCorner::ALL.map(State::id))
            .chain(InnerCorner::ALL.map(State::id));
        assert!(ids.map(StateId::as_u8).eq(0..STATE_COUNT as u8));
        let poses = Face::ALL.into_iter().flat_map(|base| {
            Spin::ALL.map(move |spin| Ramp::builder().base(base).spin(spin).build())
        });
        assert!(poses.eq(Ramp::ALL));
    }

    #[test]
    fn six_bases_and_four_spins_are_proper_rotations() {
        let mut frames = HashSet::new();
        let mut pose = Orientation::default();
        for normal in [
            IVec3::NEG_Z,
            IVec3::Z,
            IVec3::NEG_X,
            IVec3::X,
            IVec3::NEG_Y,
            IVec3::Y,
        ] {
            let start = pose;
            for _ in 0..4 {
                let [x, y, z] = pose.axes().map(|a| IVec3::from_array(a.map(i32::from)));
                assert_eq!(-z, normal);
                assert_eq!(x.cross(y), z);
                assert_eq!(x.length_squared(), 1);
                assert_eq!(y.length_squared(), 1);
                assert!(frames.insert(pose.axes()));
                let next = pose.rotate();
                assert_eq!(next.axes()[0], pose.axes()[1]);
                pose = next;
            }
            assert_eq!(pose, start);
            pose = pose.cycle_base();
        }
        assert_eq!(pose, Orientation::default());
        assert_eq!(frames.len(), 24);
    }

    #[test]
    fn state_domains_round_trip_and_only_equal_half_spaces_share_geometry() {
        assert_eq!((STATE_COUNT, SHAPE_COUNT), (74, 62));
        let mut multiplicity = [0; SHAPE_COUNT];
        for raw in 0..=u8::MAX {
            let Some(id) = StateId::from_u8(raw) else {
                assert!(raw >= 74);
                continue;
            };
            let kind = match raw {
                0 => ShapeKind::Air,
                1 => ShapeKind::Cube,
                2..=25 => ShapeKind::Ramp,
                26..=49 => ShapeKind::OuterCorner,
                50..=73 => ShapeKind::InnerCorner,
                _ => panic!("unassigned state {raw}"),
            };
            let pose = id.orientation().unwrap_or_default();
            assert_eq!(id.kind(), kind);
            assert_eq!(StateId::for_orientation(kind, pose), id);
            let shape = id.geometry();
            assert_eq!(geometry_kind(shape), kind);
            multiplicity[shape as usize] += 1;
            if kind == ShapeKind::Ramp {
                let normal = |p: Orientation| {
                    let [x, _, z] = p.axes().map(|v| IVec3::from_array(v.map(i32::from)));
                    x + z
                };
                assert_eq!(normal(pose), normal(geometry_frame(shape)));
            } else {
                assert_eq!(StateId::canonical(shape), id);
            }
        }
        for (i, n) in multiplicity.into_iter().enumerate() {
            assert_eq!(n, if matches!(i, 2..=9 | 26..=29) { 2 } else { 1 });
        }
    }
}
