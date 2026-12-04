use super::*;

pub(super) struct Pyramid {
    pub levels: Vec<[u32; 4]>,
    pub header: u32,
}

impl Pyramid {
    pub fn new([mut w, mut h]: [u32; 2]) -> Result<Self> {
        let mut src = 0u32;
        let mut levels = vec![];
        loop {
            let dst = src
                .checked_add(
                    w.checked_mul(h)
                        .ok_or_else(|| anyhow::anyhow!("Hi-Z size overflow"))?,
                )
                .ok_or_else(|| anyhow::anyhow!("Hi-Z size overflow"))?;
            levels.push([w, h, src, dst]);
            w = w.div_ceil(2);
            h = h.div_ceil(2);
            src = dst;
            if w == 1 && h == 1 {
                break;
            }
        }
        let header = src.checked_add(1).context("Hi-Z size overflow")?;
        header
            .checked_add(17)
            .context("Hi-Z camera header overflow")?;
        Ok(Self { levels, header })
    }

    pub fn build(
        &self,
        g: &mut FrameGraph,
        depth: Resource,
        voxel_winners: Option<Resource>,
        h: Resource,
        view: Resource,
        name: &str,
    ) -> Result<()> {
        for (i, &params) in self.levels.iter().enumerate() {
            let mut bindings = vec![(h, RW), (view, R)];
            let shader: &'static [u8] = if i == 0 {
                if let Some(winners) = voxel_winners {
                    bindings.push((winners, R));
                    spirv!("hiz_winners.comp")
                } else {
                    bindings.push((depth, Access::ComputeSample));
                    spirv!("hiz_depth.comp")
                }
            } else {
                spirv!("hiz.comp")
            };
            let program = compute(shader, &bindings, bytemuck::bytes_of(&params).to_vec());
            let pass = g.pass_in(
                PassPhase::Pyramids,
                &format!("{name} mip {}", i + 1),
                Op::Compute {
                    program,
                    groups: [params[0].div_ceil(16), params[1].div_ceil(16), 1],
                },
            );
            let [w, height, src, dst] = params;
            let last = i + 1 == self.levels.len();
            let next = dst + w.div_ceil(2) * height.div_ceil(2);
            // The last invocation also publishes the camera matrix and validity word.
            let end = if last { self.header + 17 } else { next };
            let bytes = |v: u32| v as usize * size_of::<f32>();
            g.buffer_ranges(
                pass,
                h,
                vec![
                    (
                        bytes(src)..bytes(dst),
                        if i == 0 {
                            Access::ComputeWrite
                        } else {
                            Access::ComputeRead
                        },
                    ),
                    (bytes(dst)..bytes(end), Access::ComputeWrite),
                ],
            )?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[ignore = "requires Vulkan descriptor heaps"]
    fn packed_hiz_mips_and_camera_match_scalar_reduction() -> Result<()> {
        let mut gpu = crate::rhi::Backend::open()?;
        let tasks = rayon::ThreadPoolBuilder::new().num_threads(2).build()?;
        for [w, h] in [[1, 1], [31, 17], [64, 2]] {
            let pyramid = Pyramid::new([w, h])?;
            let depth: Vec<f32> = (0..w * h)
                .map(|i| ((i * 97 + 19) % 256) as f32 / 256.)
                .collect();
            let mut expected = depth.clone();
            for &[width, height, src, dst] in &pyramid.levels {
                assert_eq!(dst as usize, expected.len());
                for y in 0..height.div_ceil(2) {
                    for x in 0..width.div_ceil(2) {
                        let mut farthest = 1.0_f32;
                        for dy in 0..2 {
                            for dx in 0..2 {
                                let i = src
                                    + (2 * y + dy).min(height - 1) * width
                                    + (2 * x + dx).min(width - 1);
                                farthest = farthest.min(expected[i as usize]);
                            }
                        }
                        expected.push(farthest);
                    }
                }
            }
            assert_eq!(expected.len(), pyramid.header as usize);
            let view = View {
                vp: Mat4::IDENTITY.to_cols_array(),
                screen: [w, h, pyramid.header, 0],
                ..View::zeroed()
            };
            expected.extend(view.vp);
            expected.push(1.);
            for use_winners in [false, true] {
                let mut graph = FrameGraph::new([w, h]);
                graph.display_extent = Some([expected.len() as u32, 1]);
                // When software depth is selected a stale, empty hardware depth must not be sampled.
                let hardware = if use_winners {
                    vec![0.; depth.len()]
                } else {
                    depth.clone()
                };
                let src = graph.input("input depth", bytemuck::cast_slice(&hardware).into());
                let image = graph.resource("sampled depth", Storage::Depth);
                graph.pass("upload depth", Op::WritePixels { buffer: src, image });
                let camera = graph.input("camera", bytemuck::bytes_of(&view).into());
                let mips = graph.resource(
                    "mips",
                    Storage::Buffer {
                        bytes: expected.len() * 4,
                        initial: Some(vec![0; expected.len() * 4].into()),
                    },
                );
                let winners = use_winners.then(|| {
                    let pairs: Vec<[u32; 2]> = depth
                        .iter()
                        .enumerate()
                        .map(|(i, z)| [i as u32 + 1, z.to_bits()])
                        .collect();
                    graph.input(
                        "Software depth and visibility",
                        bytemuck::cast_slice(&pairs).to_vec(),
                    )
                });
                pyramid.build(&mut graph, image, winners, mips, camera, "test Hi-Z")?;
                graph.set_output(mips);
                let frame = gpu.execute(graph.compile()?, &tasks)?;
                assert_eq!(
                    frame.pixels.as_slice(),
                    bytemuck::cast_slice::<f32, u8>(&expected),
                    "{w}x{h}"
                );
            }
        }
        Ok(())
    }
}
