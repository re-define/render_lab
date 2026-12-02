//! Raw serialized extension values on an entity. Hydrated runtime components live in `TypedPool`.
use super::*;
use serde::{Serializer, ser::SerializeMap};
use std::{borrow::Cow, ops::Index};

/// Pointer-sized `Option<Box<...>>` niche keeps empty entities at 8 bytes instead of 24 bytes.
#[derive(Default, Clone, PartialEq, Deserialize)]
#[serde(from = "BTreeMap<String, Value>")]
#[allow(clippy::box_collection)]
pub struct ComponentSet(Option<Box<BTreeMap<String, Value>>>);

impl Serialize for ComponentSet {
    fn serialize<S: Serializer>(&self, serializer: S) -> std::result::Result<S::Ok, S::Error> {
        let len = self.0.as_ref().map_or(0, |m| m.len());
        let mut map = serializer.serialize_map(Some(len))?;
        if let Some(entries) = &self.0 {
            for (k, v) in entries.iter() {
                map.serialize_entry(k, v)?;
            }
        }
        map.end()
    }
}

impl From<BTreeMap<String, Value>> for ComponentSet {
    fn from(values: BTreeMap<String, Value>) -> Self {
        Self((!values.is_empty()).then(|| Box::new(values)))
    }
}

impl<const N: usize> From<[(String, Value); N]> for ComponentSet {
    fn from(values: [(String, Value); N]) -> Self {
        BTreeMap::from(values).into()
    }
}

impl Index<&str> for ComponentSet {
    type Output = Value;
    fn index(&self, key: &str) -> &Value {
        self.get(key).expect("component key")
    }
}

impl ComponentSet {
    pub fn keys(&self) -> impl Iterator<Item = &String> {
        self.0.iter().flat_map(|m| m.keys())
    }
    pub fn is_empty(&self) -> bool {
        self.0.as_ref().is_none_or(|m| m.is_empty())
    }
    pub fn contains_key(&self, key: &str) -> bool {
        self.0.as_ref().is_some_and(|m| m.contains_key(key))
    }
    pub fn get(&self, key: &str) -> Option<&Value> {
        self.0.as_ref()?.get(key)
    }
    pub fn get_mut(&mut self, key: &str) -> Option<&mut Value> {
        self.0.as_mut()?.get_mut(key)
    }
    pub fn insert(&mut self, key: String, value: Value) {
        self.0
            .get_or_insert_with(Default::default)
            .insert(key, value);
    }
    pub fn remove(&mut self, key: &str) -> Option<Value> {
        let map = self.0.as_mut()?;
        let removed = map.remove(key);
        if map.is_empty() {
            self.0 = None;
        }
        removed
    }
    pub(super) fn read_raw<T: Clone + serde::de::DeserializeOwned + 'static>(
        &self,
        key: &str,
    ) -> Result<Option<Cow<'_, T>>> {
        self.get(key)
            .map(|v| Ok(Cow::Owned(serde_json::from_value(v.clone())?)))
            .transpose()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn raw_edits_and_archive_see_same_typed_row() -> Result<()> {
        assert_eq!(size_of::<ComponentSet>(), size_of::<usize>());
        let mut w = World::default();
        let id = w.spawn(Entity::default());
        w.set_typed_component(id, "test.value", vec![42u32]);
        assert_eq!(
            w.first_raw_component("test.value").unwrap().1,
            &serde_json::json!([42])
        );
        let c = &mut w.entities.get_mut(&id).unwrap().components;
        c.get_mut("test.value").unwrap()[0] = 7.into();
        c.insert("plugin.unregistered".into(), serde_json::json!({"x":3}));
        assert_eq!(
            w.typed_component::<Vec<u32>>(id, "test.value")?.unwrap()[0],
            7
        );
        let path = tempfile::NamedTempFile::new()?.into_temp_path();
        w.save(&path)?;
        let copy = World::load(&path)?;
        assert_eq!(
            copy.first_raw_component("plugin.unregistered").unwrap().1["x"],
            3
        );
        w.entities.remove(&id);
        w.entities.insert(id, Entity::default());
        assert!(w.typed_component::<Vec<u32>>(id, "test.value")?.is_none());
        assert!(
            w.set_local(id, Mat4::from_scale(Vec3::splat(f32::NAN)))
                .is_err()
        );
        assert_eq!(w.entities[&id].local, Mat4::IDENTITY);
        Ok(())
    }
}
