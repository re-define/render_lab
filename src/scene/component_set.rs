//! Authoring and row-edit views of extension values. Runtime values are projected to JSON on demand.
use super::*;
use serde::{Serializer, ser::SerializeMap};
use std::{borrow::Cow, ops::Index};

trait Projected: Send + Sync {
    fn value(&self) -> &dyn std::any::Any;
    fn json(&self) -> Result<&Value>;
}
struct TypedValue<T> {
    value: Arc<T>,
    projection: std::sync::OnceLock<std::result::Result<Value, String>>,
}
impl<T: Serialize + Send + Sync + 'static> Projected for TypedValue<T> {
    fn value(&self) -> &dyn std::any::Any {
        self.value.as_ref()
    }
    fn json(&self) -> Result<&Value> {
        self.projection
            .get_or_init(|| serde_json::to_value(self.value.as_ref()).map_err(|e| e.to_string()))
            .as_ref()
            .map_err(|e| anyhow::anyhow!("{e}"))
    }
}
#[derive(Clone)]
enum StoredValue {
    Raw(Value),
    Typed(Arc<dyn Projected>),
}
impl StoredValue {
    fn json(&self) -> Result<&Value> {
        match self {
            Self::Raw(v) => Ok(v),
            Self::Typed(v) => v.json(),
        }
    }
}
impl PartialEq for StoredValue {
    fn eq(&self, rhs: &Self) -> bool {
        if let (Self::Typed(a), Self::Typed(b)) = (self, rhs)
            && Arc::ptr_eq(a, b)
        {
            return true;
        }
        self.json()
            .ok()
            .zip(rhs.json().ok())
            .is_some_and(|(a, b)| a == b)
    }
}
/// Cloning a row shares its serialized components until either copy is edited.
#[derive(Default, Clone, PartialEq, Deserialize)]
#[serde(from = "BTreeMap<String, Value>")]
pub struct ComponentSet(Option<Arc<BTreeMap<String, StoredValue>>>);

impl Serialize for ComponentSet {
    fn serialize<S: Serializer>(&self, serializer: S) -> std::result::Result<S::Ok, S::Error> {
        let len = self.0.as_ref().map_or(0, |m| m.len());
        let mut map = serializer.serialize_map(Some(len))?;
        if let Some(entries) = &self.0 {
            for (k, v) in entries.iter() {
                map.serialize_entry(k, v.json().map_err(serde::ser::Error::custom)?)?;
            }
        }
        map.end()
    }
}

impl From<BTreeMap<String, Value>> for ComponentSet {
    fn from(values: BTreeMap<String, Value>) -> Self {
        Self((!values.is_empty()).then(|| {
            Arc::new(
                values
                    .into_iter()
                    .map(|(k, v)| (k, StoredValue::Raw(v)))
                    .collect(),
            )
        }))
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
    pub(crate) fn shares_storage(&self, other: &Self) -> bool {
        self.0
            .as_ref()
            .zip(other.0.as_ref())
            .is_some_and(|(a, b)| Arc::ptr_eq(a, b))
    }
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
        self.0.as_ref()?.get(key)?.json().ok()
    }
    pub fn get_mut(&mut self, key: &str) -> Option<&mut Value> {
        let entry = Arc::make_mut(self.0.as_mut()?).get_mut(key)?;
        if let StoredValue::Typed(v) = entry {
            *entry = StoredValue::Raw(v.json().ok()?.clone());
        }
        match entry {
            StoredValue::Raw(v) => Some(v),
            _ => unreachable!(),
        }
    }
    pub fn insert(&mut self, key: String, value: Value) {
        Arc::make_mut(self.0.get_or_insert_with(Default::default))
            .insert(key, StoredValue::Raw(value));
    }
    pub(super) fn attach<T: Serialize + Send + Sync + 'static>(
        &mut self,
        key: &str,
        value: Arc<T>,
    ) {
        let value = StoredValue::Typed(Arc::new(TypedValue {
            value,
            projection: Default::default(),
        }));
        Arc::make_mut(self.0.get_or_insert_with(Default::default)).insert(key.to_owned(), value);
    }
    pub(super) fn discard(&mut self, key: &str) -> bool {
        self.take(key).is_some()
    }
    pub fn remove(&mut self, key: &str) -> Option<Value> {
        match self.take(key)? {
            StoredValue::Raw(v) => Some(v),
            StoredValue::Typed(v) => v.json().ok().cloned(),
        }
    }
    fn take(&mut self, key: &str) -> Option<StoredValue> {
        if !self.contains_key(key) {
            return None;
        }
        let map = Arc::make_mut(self.0.as_mut()?);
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
        let Some(entry) = self.0.as_ref().and_then(|m| m.get(key)) else {
            return Ok(None);
        };
        if let StoredValue::Typed(v) = entry
            && let Some(value) = v.value().downcast_ref::<T>()
        {
            return Ok(Some(Cow::Borrowed(value)));
        }
        Ok(Some(Cow::Owned(T::deserialize(entry.json()?)?)))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn cloned_raw_components_detach_before_an_edit() {
        let original = ComponentSet::from([("grid".into(), serde_json::json!([1, 2]))]);
        let mut copy = original.clone();
        assert!(copy.shares_storage(&original));
        copy.get_mut("grid").unwrap()[0] = 7.into();
        assert!(!copy.shares_storage(&original));
        assert_eq!(original["grid"], serde_json::json!([1, 2]));
    }
    #[test]
    fn mutating_a_row_does_not_serialize_unedited_typed_components() -> Result<()> {
        use std::sync::atomic::{AtomicUsize, Ordering};
        static PROJECTIONS: AtomicUsize = AtomicUsize::new(0);
        #[derive(Clone, Deserialize)]
        struct Probe(u32);
        impl Serialize for Probe {
            fn serialize<S: Serializer>(&self, s: S) -> std::result::Result<S::Ok, S::Error> {
                PROJECTIONS.fetch_add(1, Ordering::SeqCst);
                self.0.serialize(s)
            }
        }
        let mut w = World::default();
        let id = w.spawn(Entity::default());
        w.set_typed_component(id, "probe", Probe(23));
        w.entities.get_mut(&id).unwrap().name = "edited".into();
        let read = w.typed_component::<Probe>(id, "probe")?.unwrap();
        assert!(matches!(read, Cow::Borrowed(_)));
        assert_eq!(read.0, 23);
        assert_eq!(PROJECTIONS.load(Ordering::SeqCst), 0);
        assert_eq!(w.raw_component(id, "probe"), Some(&Value::from(23)));
        assert_eq!(w.raw_component(id, "probe"), Some(&Value::from(23)));
        assert_eq!(PROJECTIONS.load(Ordering::SeqCst), 1);
        Ok(())
    }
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
