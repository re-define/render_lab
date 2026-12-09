//! Public render entry points and module ownership.
pub mod accel;
pub mod denoise;
pub mod features;
pub mod geometry;
pub mod lighting;
pub mod lights;
pub mod material;
pub(crate) mod outline;
pub mod particles;
pub mod pipeline;
pub mod post;
pub mod scene;
pub(crate) mod visibility;

use crate::{rdg::*, scene::*};
pub(crate) use accel::RayShadowHints;
use anyhow::{Result, ensure};
pub(crate) use atlas::{Atlas, AtlasCache};
use bytemuck::{Pod, Zeroable};
pub(crate) use draw_list::OrdinaryDrawList;
pub(crate) use frame_graph::FrameStamp;
pub(crate) use geometry::Geometry;
pub use geometry::clusters;
use geometry::draw_list;
#[cfg(test)]
pub(crate) use geometry::visibility_mesh;
pub use geometry::{AllTriangles, GeometrySelection};
pub(crate) use geometry::{MeshCache, PosedSurface, rigid_triangles};
pub use geometry::{SkinnedLodSettings, SurfaceBuffers};
use glam::{Mat3, Mat4, Vec3};
pub use lighting::ibl;
pub use lights::RenderLight;
use material::atlas;
use pipeline::frame_graph;
use pipeline::stream_resources;
pub use pipeline::{FrameGraph, FramePlan, FrameProducts};
use rayon::prelude::*;
use std::{collections::BTreeMap, sync::Arc};
pub use stream_resources::AtlasMapping;
use visibility::motion;
pub(crate) use visibility::{
    ResolveInputs, SurfacePrefix, VisibilityTargets, raster_plain, raster_surface,
};

pub use accel::Surface as RaySurface;
pub(crate) use motion::MotionSource;
pub use scene::{
    Camera, CameraControl, CameraInput, CameraMode, CameraRoute, ExtractionStats, GeometryPath,
    MaterialId, MeshAsset, MeshId, RenderInstance, RenderPoseOverrides, RenderScene,
    SceneExtractor, Snapshot, ViewId, perspective_reverse_rh,
};
pub use scene::{SnapshotComponent, SnapshotContext, SnapshotRegistry, SnapshotValue};

pub use material::{LightingInput, MaterialCode, MaterialPrograms};
pub(crate) use material::{ShadeItem, SurfaceInstance, material_code, spirv};
use pipeline::transparency;
pub(crate) use pipeline::{DisplayLayers, DrawContext, SceneLayers, build_frame_with_post};
pub use pipeline::{Forward, Technique, VisibilityRenderer};
