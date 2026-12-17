use crate::{GeometryId, STATE_COUNT, STATE_GEOMETRY, SYMBOL_AIR, StateId};

#[derive(Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Debug)]
#[repr(transparent)]
pub struct MaterialId(pub u8);

#[derive(Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Default)]
#[repr(transparent)]
pub struct Symbol(pub u16);

#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
#[repr(transparent)]
pub struct FullSymbol(Symbol);

impl FullSymbol {
    pub const fn new(symbol: Symbol) -> Option<Self> {
        if symbol.0 as u8 == StateId::CUBE.as_u8() {
            Some(Self(symbol))
        } else {
            None
        }
    }

    pub const fn with_material(material: u8) -> Self {
        Self(Symbol::cube(material))
    }

    pub const fn symbol(self) -> Symbol {
        self.0
    }
}

impl Symbol {
    pub const AIR: Self = Self(SYMBOL_AIR);
    pub const STATE_MASK: u16 = 0xff;
    pub const MATERIAL_MASK: u16 = 0xff00;

    pub const fn new(state: StateId, material: MaterialId) -> Self {
        assert!(
            state.as_u8() != StateId::AIR.as_u8() || material.0 == 0,
            "空气不能带材质"
        );
        Self(((material.0 as u16) << 8) | state.as_u8() as u16)
    }

    pub const fn cube(material: u8) -> Self {
        Self::new(StateId::CUBE, MaterialId(material))
    }

    pub const fn from_geometry(geometry: u8, material: u8) -> Self {
        let shape = GeometryId::from_u8(geometry).expect("几何号未注册");
        Self::new(StateId::canonical(shape), MaterialId(material))
    }

    pub const fn try_from_raw(raw: u16) -> Option<Self> {
        let symbol = Self(raw);
        if symbol.is_valid() {
            Some(symbol)
        } else {
            None
        }
    }

    pub const fn is_valid(self) -> bool {
        let id = self.0 as u8;
        self.is_air() || (id != 0 && (id as usize) < STATE_COUNT)
    }

    pub const fn state(self) -> StateId {
        assert!(self.is_valid(), "非法体素符号");
        StateId::from_u8(self.0 as u8).unwrap()
    }

    pub const fn shape(self) -> u8 {
        STATE_GEOMETRY[self.state().as_u8() as usize]
    }

    pub const fn material(self) -> u8 {
        (self.0 >> 8) as u8
    }

    pub const fn is_air(self) -> bool {
        self.0 == SYMBOL_AIR
    }
}

impl core::fmt::Debug for Symbol {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        if self.is_air() {
            return f.write_str("Symbol(AIR)");
        }
        if !self.is_valid() {
            return write!(f, "Symbol(invalid={:#06x})", self.0);
        }
        f.debug_tuple("Symbol")
            .field(&self.state().properties())
            .field(&self.material())
            .finish()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Face, Ramp, Shape, Spin};

    #[test]
    fn air_is_zero() {
        assert_eq!(Symbol::AIR, Symbol(0));
        assert!(Symbol::AIR.is_air());
        assert_eq!(Symbol::default(), Symbol::AIR);
        assert_eq!(Symbol::new(StateId::AIR, MaterialId(0)), Symbol::AIR);
    }

    #[test]
    fn every_word_preserves_both_bytes_or_is_rejected() {
        assert_eq!(size_of::<Symbol>(), 2);
        for raw in 0..=u16::MAX {
            let [id, material] = raw.to_le_bytes();
            let valid = raw == 0 || (1..=73).contains(&id);
            assert_eq!(Symbol::try_from_raw(raw), valid.then_some(Symbol(raw)));
            assert_eq!(
                FullSymbol::new(Symbol(raw)).map(FullSymbol::symbol),
                (id == 1).then_some(Symbol(raw))
            );
            if !valid {
                continue;
            }
            let symbol = Symbol::new(StateId::from_u8(id).unwrap(), MaterialId(material));
            assert_eq!(symbol.0, raw);
            assert_eq!(symbol.material(), material);
            assert_eq!(symbol.state().as_u8(), id);
            assert_eq!(symbol.shape(), symbol.state().geometry().as_u8());
        }
    }

    #[test]
    fn distinct_ramp_states_survive_shared_geometry() {
        let a = Ramp::builder().build();
        let b = Ramp::builder().base(Face::NegX).spin(Spin::Deg0).build();
        let [a, b] = [a, b].map(|r| Symbol::new(r.id(), MaterialId(255)));
        assert_ne!(a, b);
        assert_eq!(a.shape(), b.shape());
        assert_eq!(a, Symbol::from_geometry(Shape::RampUpXPos.as_u8(), 255));
        assert_eq!(a.0, 0xff02);
    }

    #[test]
    #[should_panic(expected = "空气不能带材质")]
    fn air_with_material_is_not_constructible() {
        let _ = Symbol::new(StateId::AIR, MaterialId(1));
    }
}
