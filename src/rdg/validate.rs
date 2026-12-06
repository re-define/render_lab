//! Validate per-pass resource contracts before scheduling or Vulkan recording.
use super::*;
use std::collections::{BTreeMap, BTreeSet};

impl Graph {
    pub(super) fn validate_pass(
        &self,
        p: &Pass,
        uses: &[(Resource, Access)],
        defined: &[bool],
        tlas_sources: &mut BTreeMap<Resource, BTreeSet<Resource>>,
    ) -> Result<()> {
        if let Some(d) = p.op.program() {
            ensure!(
                matches!(
                    (&p.op, d.shader),
                    (
                        Op::Draw {
                            count: DrawCount::Vertices { .. },
                            ..
                        },
                        Shader::VertexFragment(..)
                    ) | (
                        Op::Draw {
                            count: DrawCount::Mesh(..) | DrawCount::MeshIndirect { .. },
                            ..
                        },
                        Shader::Mesh(..) | Shader::TaskMesh(..)
                    ) | (
                        Op::Compute { .. } | Op::ComputeIndirect { .. } | Op::RayQuery { .. },
                        Shader::Compute(_)
                    ) | (
                        Op::TraceRays { .. },
                        Shader::RayTracing(..)
                            | Shader::ClusterShadows(..)
                            | Shader::ClusterRays(..)
                    )
                ),
                "shader kind differs from pass"
            );
            ensure!(
                d.bindings.iter().all(|(_, a)| match p.op {
                    Op::Draw { .. } => matches!(
                        a,
                        Access::Vertex
                            | Access::Task
                            | Access::Mesh
                            | Access::MeshFragment
                            | Access::Fragment
                            | Access::FragmentSample
                    ),
                    Op::TraceRays { .. } =>
                        matches!(a, Access::RayRead | Access::RayWrite | Access::RayReadWrite),
                    _ => matches!(
                        a,
                        Access::ComputeRead
                            | Access::ComputeSample
                            | Access::ComputeWrite
                            | Access::ComputeWriteThenRead
                            | Access::ComputeReadWrite
                            | Access::ComputeImageWrite
                            | Access::ComputeImageReadWrite
                    ),
                }),
                "invalid shader binding access"
            );
            let ray_bytes = if matches!(p.op, Op::TraceRays { .. } | Op::RayQuery { .. }) {
                8
            } else {
                0
            };
            super::spirv::validate_bindings(d, ray_bytes, self)
                .with_context(|| format!("pass '{}'", p.name))?;
        }
        let acceleration = |r: Resource| match self.resources.get(r.0) {
            Some((_, Storage::Acceleration(shape))) => Some(*shape),
            _ => None,
        };
        let fits = |r: Resource, bytes: u64| matches!(self.resources.get(r.0),Some((_,Storage::Buffer{bytes:size,..})) if *size as u64>=bytes);
        if !self.index.imported_buffers.is_empty() || !self.index.upload_sources.is_empty() {
            for &(r, a) in uses {
                let meta = self.resource_meta.get(r.0);
                ensure!(
                    !a.writes()
                        || !meta.is_some_and(|m| m.flags.imported_buffer)
                        || matches!(&p.op, Op::CopyImportedBuffers { copies } if copies.iter().any(|c| c.dst == r)),
                    "stream pages are immutable after upload"
                );
                ensure!(
                    self.index.upload_sources.is_empty()
                        || meta.is_none_or(|m| m.upload_target.is_none())
                        || matches!(&p.op, Op::CopyImportedBuffers { copies } if copies.iter().any(|c| c.src == r)),
                    "page staging is transfer-only"
                );
            }
        }
        match p.op {
            Op::UploadAtlas {
                image,
                ref spans,
                preserve,
                ..
            } => {
                let d = self
                    .image_desc(image)
                    .context("atlas destination needs an image")?;
                ensure!(
                    !preserve && d.format == ImageFormat::Rgba8 && !spans.is_empty(),
                    "invalid atlas format or spans"
                );
                for span in spans.iter() {
                    let [w, h] = span.extent;
                    let size = u64::from(w)
                        .checked_mul(h.into())
                        .and_then(|v| v.checked_mul(4))
                        .and_then(|v| v.checked_add(span.byte_offset));
                    ensure!(
                        w > 0
                            && h > 0
                            && span.byte_offset.is_multiple_of(4)
                            && size.is_some_and(|end| fits(span.source, end))
                            && (0..2).all(|i| span.origin[i]
                                .checked_add(span.extent[i])
                                .is_some_and(|v| v <= d.extent[i])),
                        "atlas tile exceeds allocation"
                    );
                }
            }
            Op::CopyImportedBuffers { ref copies } => {
                ensure!(!copies.is_empty(), "empty streaming page copy batch");
                for copy in copies {
                    ensure!(
                        copy.bytes > 0
                            && copy.bytes.is_multiple_of(4)
                            && self
                                .resource_meta
                                .get(copy.src.0)
                                .and_then(|m| m.upload_target)
                                == Some(copy.dst)
                            && self
                                .resource_meta
                                .get(copy.dst.0)
                                .is_some_and(|m| m.flags.imported_buffer)
                            && matches!(
                                self.resources.get(copy.src.0),
                                Some((_, Storage::Buffer { bytes: size, .. })) if *size == copy.bytes
                            )
                            && fits(copy.dst, copy.bytes as u64),
                        "invalid streaming page copy"
                    );
                }
            }
            Op::HostRead(r) | Op::Counters { buffer: r, .. } => {
                ensure!(
                    self.host_readable_buffer(r),
                    "host reads require a frame-local host-readable buffer"
                );
            }
            Op::BuildClusters {
                records,
                vertices,
                indices,
                addresses,
                count,
                output,
            } => {
                let Some(AccelerationShape::TriangleClusters {
                    count: n,
                    vertices: nv,
                    triangles: nt,
                }) = acceleration(output)
                else {
                    anyhow::bail!("expected triangle CLAS storage")
                };

                ensure!(
                    n > 0
                        && nv > 0
                        && nt > 0
                        && fits(records, 64 * u64::from(n))
                        && fits(count, 4)
                        && fits(addresses, 8 * u64::from(n))
                        && fits(vertices, 12 * u64::from(nv))
                        && fits(indices, 4 * u64::from(nt))
                        && !defined[output.0],
                    "invalid CLAS build buffers"
                );
            }
            Op::BuildClusterBottom {
                clusters,
                output,
                addresses,
                record,
            } => {
                let Some(AccelerationShape::ClusterBottom { count }) = acceleration(output) else {
                    anyhow::bail!("expected cluster BLAS")
                };
                ensure!(
                    matches!(acceleration(clusters),Some(AccelerationShape::TriangleClusters{count:n,..}) if n==count)
                        && fits(record, 16)
                        && fits(addresses, 8 * u64::from(count))
                        && !defined[output.0],
                    "invalid cluster BLAS input"
                );
            }
            Op::BuildBlas { ref builds } => {
                ensure!(!builds.is_empty(), "empty BLAS batch");
                let mut batch_outputs = BTreeSet::new();
                for b in builds {
                    let Some(AccelerationShape::Triangles { count, vertices: n }) =
                        acceleration(b.output)
                    else {
                        anyhow::bail!("expected BLAS")
                    };
                    ensure!(
                        n > 0
                            && count > 0
                            && b.vertex_offset.is_multiple_of(32)
                            && b.vertex_offset
                                .checked_add(u64::from(n) * 32)
                                .is_some_and(|end| fits(b.vertices, end))
                            && fits(b.indices, u64::from(count) * 12),
                        "invalid ray geometry streams"
                    );
                    ensure!(
                        !defined[b.output.0] && batch_outputs.insert(b.output),
                        "duplicate BLAS build"
                    );
                    ensure!(fits(b.topology, 1), "invalid BLAS topology version buffer");
                }
            }
            Op::BuildTlas {
                ref instances,
                output,
            } => {
                ensure!(
                    acceleration(output)
                        == Some(AccelerationShape::Instances {
                            count: instances.len().try_into()?
                        })
                        && !instances.is_empty(),
                    "invalid TLAS instance count"
                );
                ensure!(
                    instances.iter().all(|i| matches!(
                        acceleration(i.blas),
                        Some(
                            AccelerationShape::Triangles { .. }
                                | AccelerationShape::ClusterBottom { .. }
                        )
                    ) && i.first_triangle <= 0xffffff),
                    "invalid ray instance"
                );
                ensure!(
                    tlas_sources
                        .insert(output, instances.iter().map(|i| i.blas).collect())
                        .is_none(),
                    "duplicate TLAS build"
                );
            }
            Op::TraceRays {
                tlas,
                ref blases,
                ref program,
                ..
            }
            | Op::RayQuery {
                tlas,
                ref blases,
                ref program,
                ..
            } => {
                ensure!(
                    tlas_sources.get(&tlas) == Some(&blases.iter().copied().collect()),
                    "ray trace must declare all referenced BLAS"
                );
                ensure!(
                    program.shader.supports_clusters()
                        || !blases.iter().any(|&r| matches!(
                            acceleration(r),
                            Some(AccelerationShape::ClusterBottom { .. })
                        )),
                    "tracing a cluster BLAS requires a cluster-capable ray pipeline"
                );
            }
            Op::Dlss(dlss) => {
                let source = |format| Some(ImageDesc::new(self.extent, format));
                ensure!(
                    self.image_desc(dlss.color) == source(ImageFormat::Rgba32Float)
                        && self.image_desc(dlss.depth) == source(ImageFormat::Depth)
                        && self.image_desc(dlss.motion) == source(ImageFormat::Rg16Float)
                        && self.image_desc(dlss.output)
                            == Some(ImageDesc::new(
                                self.output_extent(),
                                ImageFormat::Rgba32Float
                            )),
                    "incompatible DLSS image inputs"
                );
            }
            _ => (),
        }
        if let Op::ComputeIndirect { args, offset, .. }
        | Op::Draw {
            count: DrawCount::MeshIndirect { args, offset },
            ..
        } = p.op
        {
            ensure!(
                matches!(self.resources.get(args.0),Some((_,Storage::Buffer{bytes,..})) if offset.is_multiple_of(4) && offset.checked_add(12).is_some_and(|end|end<=*bytes as u64)),
                "invalid indirect argument range"
            );
        }
        if let Op::Draw {
            ref program,
            color,
            depth,
            ..
        } = p.op
        {
            let color = self.image_desc(color).context("draw needs a color image")?;
            let depth = self.image_desc(depth).context("draw needs a depth image")?;
            ensure!(
                color.extent == depth.extent
                    && color.extent.iter().all(|&n| n > 0)
                    && color.format != ImageFormat::Depth
                    && depth.format == ImageFormat::Depth,
                "incompatible draw attachments"
            );
            if let Some(desc) = p.pipeline_desc {
                ensure!(
                    desc.color_format == color.format
                        && desc.depth_format.is_none_or(|f| f == depth.format),
                    "graphics pipeline description disagrees with draw attachment formats"
                );
            }
            if let Some(output_kind) = super::spirv::fragment_color_output(program.shader)? {
                let expected = match color.format {
                    ImageFormat::Visibility => ScalarKind::Unsigned,
                    ImageFormat::Rgba8 | ImageFormat::Rgba32Float | ImageFormat::Rg16Float => {
                        ScalarKind::Float
                    }
                    ImageFormat::Depth => unreachable!(),
                };
                ensure!(
                    output_kind == expected,
                    "fragment location 0 scalar kind {:?} does not match color attachment {:?}",
                    output_kind,
                    color.format
                );
            }
        }
        if let Op::Present(r) | Op::ExportBuffer(r) = p.op {
            ensure!(
                matches!(self.resources.get(r.0), Some((_, Storage::Buffer { .. }))),
                "device output needs a buffer"
            );
        }
        if let Op::Counters {
            buffer,
            first,
            ref labels,
        } = p.op
        {
            ensure!(
                matches!(self.resources.get(buffer.0),Some((_,Storage::Buffer{bytes,..})) if first.checked_add(labels.len()).is_some_and(|words|words<=bytes/4)),
                "invalid counter range"
            );
        }
        if let Op::ReadPixels { image, buffer } | Op::WritePixels { image, buffer } = p.op {
            let image = self
                .image_desc(image)
                .context("pixel copy needs an image")?;
            let pixels = u64::from(image.extent[0]) * u64::from(image.extent[1]);
            ensure!(
                matches!(self.resources.get(buffer.0),Some((_,Storage::Buffer{bytes:n,..})) if *n as u64 / image.format.bytes_per_pixel() >= pixels),
                "undersized pixel copy buffer"
            );
        }
        Ok(())
    }
}

impl Storage {
    pub(super) fn permits(&self, a: Access) -> bool {
        match self {
            Storage::Color
            | Storage::Image(ImageDesc {
                format: ImageFormat::Visibility,
                ..
            }) => matches!(
                a,
                Access::ColorClear
                    | Access::ColorLoad
                    | Access::CopySrc
                    | Access::CopyDst
                    | Access::ComputeSample
                    | Access::FragmentSample
                    | Access::ComputeImageWrite
                    | Access::ComputeImageReadWrite
                    | Access::SdkImageRead
            ),
            Storage::Depth
            | Storage::Image(ImageDesc {
                format: ImageFormat::Depth,
                ..
            }) => matches!(
                a,
                Access::DepthClear
                    | Access::DepthLoad
                    | Access::CopySrc
                    | Access::CopyDst
                    | Access::ComputeSample
                    | Access::FragmentSample
                    | Access::SdkImageRead
            ),
            Storage::Image(ImageDesc {
                format: ImageFormat::Rgba8 | ImageFormat::Rgba32Float | ImageFormat::Rg16Float,
                ..
            }) => matches!(
                a,
                Access::ColorClear
                    | Access::ColorLoad
                    | Access::ComputeSample
                    | Access::FragmentSample
                    | Access::ComputeImageWrite
                    | Access::ComputeImageReadWrite
                    | Access::SdkImageRead
                    | Access::SdkImageWrite
                    | Access::CopySrc
                    | Access::CopyDst
            ),
            Storage::Buffer { .. } => !matches!(
                a,
                Access::ColorLoad
                    | Access::ColorClear
                    | Access::DepthLoad
                    | Access::DepthClear
                    | Access::AccelerationWrite
                    | Access::AccelerationRead
                    | Access::ComputeAcceleration
                    | Access::RayAcceleration
                    | Access::ComputeSample
                    | Access::FragmentSample
                    | Access::ComputeImageWrite
                    | Access::ComputeImageReadWrite
                    | Access::SdkImageRead
                    | Access::SdkImageWrite
            ),
            Storage::Acceleration(_) => matches!(
                a,
                Access::AccelerationWrite
                    | Access::AccelerationRead
                    | Access::ComputeAcceleration
                    | Access::RayAcceleration
            ),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn trace_pipeline_must_support_the_referenced_cluster_bottom() {
        let mut graph = Graph::new([1, 1]);
        let bottom = graph.resource(
            "cluster BLAS",
            Storage::Acceleration(AccelerationShape::ClusterBottom { count: 1 }),
        );
        let tlas = graph.resource(
            "TLAS",
            Storage::Acceleration(AccelerationShape::Instances { count: 1 }),
        );
        let mut sources = BTreeMap::from([(tlas, BTreeSet::from([bottom]))]);
        for shader in [
            Shader::RayTracing(&[], &[], &[]),
            Shader::ClusterShadows(&[], &[], &[]),
        ] {
            let index = graph.pass(
                "probe",
                Op::TraceRays {
                    extent: [1, 1],
                    tlas,
                    blases: vec![bottom],
                    program: Dispatch {
                        shader,
                        bindings: vec![],
                        push: vec![],
                    },
                },
            );
            let result = graph.validate_pass(
                &graph.passes[index],
                &graph.expanded_uses().unwrap()[index],
                &[true; 2],
                &mut sources,
            );
            assert_eq!(result.is_ok(), shader.supports_clusters());
        }
    }

    #[test]
    fn blas_version_must_reference_a_buffer_before_preparing_the_frame() {
        let mut graph = Graph::new([1, 1]);
        let vertices = graph.input("vertices", vec![0; 96]);
        let indices = graph.input("indices", vec![0; 12]);
        let output = graph.resource(
            "BLAS",
            Storage::Acceleration(AccelerationShape::Triangles {
                count: 1,
                vertices: 3,
            }),
        );
        graph.pass(
            "build",
            Op::BuildBlas {
                builds: vec![BlasBuild {
                    vertices,
                    vertex_offset: 0,
                    indices,
                    topology: Resource(usize::MAX),
                    output,
                }],
            },
        );
        assert!(
            graph
                .compile()
                .err()
                .unwrap()
                .to_string()
                .contains("topology")
        );
    }

    #[test]
    fn invalid_graphs_and_aliased_history_keys_fail_before_recording() {
        let compute = |g: &mut Graph, name: &str, bindings: Vec<(Resource, Access)>| {
            g.pass(
                name,
                Op::Compute {
                    program: Dispatch {
                        shader: Shader::Compute(&[]),
                        bindings,
                        push: vec![],
                    },
                    groups: [1; 3],
                },
            )
        };
        let mut g = Graph::new([1, 1]);
        let r = g.resource(
            "empty",
            Storage::Buffer {
                bytes: 8,
                initial: None,
            },
        );
        compute(&mut g, "bad", vec![(r, Access::ComputeRead)]);
        assert!(g.compile().is_err());

        let mut g = Graph::new([1, 1]);
        let a = compute(&mut g, "a", vec![]);
        let b = compute(&mut g, "b", vec![]);
        g.passes[a].after.push(b);
        g.passes[b].after.push(a);
        assert!(g.compile().is_err());

        let mut g = Graph::new([32, 32]);
        g.history_buffer("first", 17, 16);
        g.history_buffer("second", 17, 16);
        assert!(g.compile().is_err());
    }
}
