// Adapted by Isleward from Rapier b0f27467, src/data/modified_objects.rs (Apache-2.0, see LICENSE-RAPIER).
use core::marker::PhantomData;
use core::ops::Deref;

#[derive(Clone, Debug)]
pub struct ModifiedObjects<Handle, Object>(Vec<Handle>, PhantomData<Object>);

impl<Handle, Object> Default for ModifiedObjects<Handle, Object> {
    fn default() -> Self {
        Self(Vec::new(), PhantomData)
    }
}

pub trait HasModifiedFlag {
    fn has_modified_flag(&self) -> bool;
    fn set_modified_flag(&mut self);
}

impl<Handle, Object> Deref for ModifiedObjects<Handle, Object> {
    type Target = Vec<Handle>;
    fn deref(&self) -> &Self::Target {
        &self.0
    }
}

impl<Handle, Object: HasModifiedFlag> ModifiedObjects<Handle, Object> {
    pub fn clear(&mut self) {
        self.0.clear()
    }

    pub fn push_once(&mut self, handle: Handle, object: &mut Object) {
        if !object.has_modified_flag() {
            self.push_unchecked(handle, object);
        }
    }

    pub fn push_unchecked(&mut self, handle: Handle, object: &mut Object) {
        object.set_modified_flag();
        self.0.push(handle);
    }
}
