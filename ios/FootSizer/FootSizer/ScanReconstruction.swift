import Foundation
import simd

/// Turns a recorded sweep into the two 3D models the app shows side by side:
///
///   * a **coloured point cloud** — the raw depth samples, thinned to one point per 2 mm
///     voxel that at least two frames agree on;
///   * a **textured mesh** — the samples fused into a signed-distance volume, a surface
///     extracted from it, and each triangle painted from the keyframe photo that sees it best.
///
/// Both come out in a *model frame*: metres, Y up along the floor normal, the floor at
/// y = 0 and the tapped point at the origin. Pure maths (no UIKit / SceneKit) so it also
/// builds on macOS for offline replays of recorded bundles.
enum ScanReconstruction {

    struct Keyframe {
        /// Camera → world, as ARKit reports it.
        var cameraTransform: simd_float4x4
        /// fx, fy, cx, cy divided by the image width / height.
        var intrinsics: SIMD4<Float>
        /// The depth frame taken at the same instant (it shares that frame's pose correction).
        var frameIndex: Int? = nil
    }

    struct Input {
        var points: [SIMD3<Float>]
        /// Per point, the frame it came from. Empty = one frame. A frame's points are contiguous.
        var frameIndex: [UInt8] = []
        /// Tight sRGB r,g,b bytes per point, or empty.
        var colors: [UInt8] = []
        /// World position of the camera for each frame index.
        var cameraPositions: [Int: SIMD3<Float>] = [:]
        var verticalAxis: Int = 1
        /// The tapped point (world). Defaults to the centroid.
        var center: SIMD3<Float>?
        /// `points` are raw per-frame samples (not yet fused by consensus on the device).
        var rawFrames = true
        var keyframes: [Keyframe] = []
    }

    struct Options {
        var cloudVoxelM: Float = 0.002
        var meshVoxelM: Float = 0.003
        /// How far in front of / behind each depth sample the volume is updated, in voxels.
        var truncFrontVoxels: Int = 4
        var truncBackVoxels: Int = 3
        /// A voxel counts only when this many different frames saw it (fewer for short sweeps).
        var minFrames: Int = 3
        var maxVoxels: Int = 2_000_000
        var smoothIterations: Int = 2
        /// Mesh islands smaller than this share of the largest one are dropped.
        var minComponentShare: Float = 0.15
        /// A keyframe may paint a triangle only when it sees it at least this square-on.
        var minViewCosine: Float = 0.3
        /// Re-align each frame to the others before fusing (ARKit poses drift by 10–25 mm
        /// over a sweep, which otherwise smears every surface).
        /// The foot-only mesh: how far past the locked-on footprint to keep (the lock-on
        /// stops short of the thin toe and heel tips), where the sole and leg are cut, and
        /// how hard it is smoothed.
        var footMarginM: Float = 0.015
        var footFloorCutM: Float = 0.005
        var footTopM: Float = 0.10
        var footSmoothIterations: Int = 6
        /// Rays that must cross a voxel before it counts as empty space (a few stray depth
        /// readings do pass through the leg).
        var footCarveRays: Int = 3
        /// Passes of a 1-2-1 blur over the solid field before the surface is extracted.
        var footBlurPasses = 3
        var registerFrames = true
        var registrationVoxelM: Float = 0.006
        var registrationIterations: Int = 6
        /// How far a frame may be moved from its ARKit pose; more than this is distrusted.
        var maxCorrectionM: Float = 0.04
        var maxCorrectionRad: Float = 0.09
    }

    struct Cloud {
        var points: [SIMD3<Float>] = []
        /// sRGB 0…1 per point, or empty when the scan has no colour.
        var colors: [SIMD3<Float>] = []
    }

    /// Triangles painted from one keyframe photo. Vertices are not shared with other patches.
    struct Patch {
        var keyframe: Int
        var positions: [SIMD3<Float>] = []
        var normals: [SIMD3<Float>] = []
        /// (0, 0) is the photo's top-left.
        var uvs: [SIMD2<Float>] = []
        var triangles: [UInt32] = []
    }

    struct Mesh {
        var positions: [SIMD3<Float>] = []
        var normals: [SIMD3<Float>] = []
        /// sRGB 0…1 per vertex, or empty when the scan has no colour.
        var colors: [SIMD3<Float>] = []
        /// Every triangle, as indices into `positions`.
        var triangles: [UInt32] = []
        var patches: [Patch] = []
        /// The triangles no keyframe sees (drawn with vertex colours).
        var plainTriangles: [UInt32] = []

        var texturedShare: Float {
            triangles.isEmpty ? 0 : 1 - Float(plainTriangles.count) / Float(triangles.count)
        }
    }

    struct Model {
        var cloud = Cloud()
        var mesh = Mesh()
        /// Just the foot: closed, smoothed, no colour, centred over the origin. Empty when
        /// the measurement engine could not lock onto a foot.
        var footMesh = Mesh()
        var footRadius: Float = 0.2
        /// Radius of a sphere around the origin that holds the model.
        var radius: Float = 0.25
        var hasColor = false
        /// The keyframes in the model frame, after frame registration.
        var keyframes: [Keyframe] = []
    }

    // MARK: - Entry point

    static func build(_ input: Input, options: Options = Options()) -> Model {
        guard input.points.count >= 50 else { return Model() }
        let frame = ModelFrame(input: input)
        var pts = input.points.map(frame.toModel)
        let hasColor = input.colors.count == pts.count * 3
        let frameIndex = input.frameIndex.count == pts.count ? input.frameIndex : []

        var cams: [Int: SIMD3<Float>] = [:]
        for (k, v) in input.cameraPositions { cams[k] = frame.toModel(v) }
        var keyframes = input.keyframes.map {
            Keyframe(cameraTransform: frame.worldToModel * $0.cameraTransform, intrinsics: $0.intrinsics, frameIndex: $0.frameIndex)
        }
        if options.registerFrames, !frameIndex.isEmpty {
            let corrections = registerFrames(points: &pts, frameIndex: frameIndex, cameraPositions: &cams, options: options)
            for i in keyframes.indices {
                if let f = keyframes[i].frameIndex, let c = corrections[f] {
                    keyframes[i].cameraTransform = c * keyframes[i].cameraTransform
                }
            }
        }

        var model = Model()
        model.hasColor = hasColor
        model.keyframes = keyframes
        model.cloud = fuseCloud(points: pts, colors: hasColor ? input.colors : [], frameIndex: frameIndex, options: options)
        // The foot the measurement locked onto, in the model frame.
        let up = input.verticalAxis
        let horiz = [0, 1, 2].filter { $0 != up }
        let engineInput = input.rawFrames && !frameIndex.isEmpty
            ? FootMeasurementGeometry.fuseFrames(points: input.points, frameIndex: frameIndex)
            : input.points
        let seed = input.center.map { SIMD2<Float>($0[horiz[0]], $0[horiz[1]]) }
        let footPoints = (FootMeasurementGeometry.measure(points: engineInput, verticalAxis: up, seed: seed)?
            .isolatedPoints ?? []).map(frame.toModel)

        if let volume = fuseVolume(
            points: pts, colors: hasColor ? input.colors : [], frameIndex: frameIndex,
            cameraPositions: cams, options: options
        ) {
            let need = UInt8(max(1, min(options.minFrames, volume.frameSet.count / 3)))
            model.mesh = extractSurface(
                volume, minFrames: need, minComponentShare: options.minComponentShare,
                smoothIterations: options.smoothIterations
            )
            // Last: this rewrites the volume.
            model.footMesh = footMesh(volume, minFrames: need, footPoints: footPoints, allPoints: pts, options: options)
            var fr: Float = 0.05
            for p in model.footMesh.positions { fr = max(fr, simd_length(p)) }
            model.footRadius = fr
        }
        if !keyframes.isEmpty {
            assignTexture(&model.mesh, keyframes: keyframes, options: options)
        } else {
            model.mesh.plainTriangles = model.mesh.triangles
        }
        var r: Float = 0.05
        for p in model.cloud.points { r = max(r, simd_length(p)) }
        model.radius = r
        return model
    }

    // MARK: - Model frame

    /// World → model: floor at y = 0, Y along the floor normal, origin under the tap.
    struct ModelFrame {
        var worldToModel: simd_float4x4

        init(input: Input) {
            let up = input.verticalAxis
            let horiz = [0, 1, 2].filter { $0 != up }
            let a0 = horiz[0], a1 = horiz[1]
            let plane = FootMeasurementGeometry.floorPlane(points: input.points, verticalAxis: up)

            var n = SIMD3<Float>(repeating: 0)
            n[up] = 1
            n[a0] = Float(-plane.a)
            n[a1] = Float(-plane.b)
            n = simd_normalize(n)

            var origin: SIMD3<Float>
            if let c = input.center {
                origin = c
            } else {
                var s = SIMD3<Double>(repeating: 0)
                for p in input.points { s += SIMD3<Double>(Double(p.x), Double(p.y), Double(p.z)) }
                s /= Double(input.points.count)
                origin = SIMD3<Float>(Float(s.x), Float(s.y), Float(s.z))
            }
            origin[up] = Float(plane.a * Double(origin[a0]) + plane.b * Double(origin[a1]) + plane.c)

            var ref = SIMD3<Float>(repeating: 0)
            ref[a0] = 1
            let x = simd_normalize(ref - simd_dot(ref, n) * n)
            let z = simd_cross(x, n)
            // Rows of the rotation are the model axes expressed in world coordinates.
            let rot = simd_float3x3(rows: [x, n, z])
            let t = -(rot * origin)
            worldToModel = simd_float4x4(
                SIMD4<Float>(rot.columns.0, 0),
                SIMD4<Float>(rot.columns.1, 0),
                SIMD4<Float>(rot.columns.2, 0),
                SIMD4<Float>(t, 1)
            )
        }

        func toModel(_ p: SIMD3<Float>) -> SIMD3<Float> {
            let v = worldToModel * SIMD4<Float>(p, 1)
            return SIMD3<Float>(v.x, v.y, v.z)
        }
    }

    // MARK: - Point cloud

    private struct VoxelKey: Hashable { let x: Int32; let y: Int32; let z: Int32 }

    /// One point per occupied voxel (mean position and colour), keeping only voxels that at
    /// least two frames hit — a single frame's stray samples (flying pixels at edges) go.
    static func fuseCloud(points: [SIMD3<Float>], colors: [UInt8], frameIndex: [UInt8], options: Options) -> Cloud {
        struct Acc { var p: SIMD3<Float>; var c: SIMD3<Float>; var n: Float; var last: UInt8; var frames: Int }
        let hasColor = colors.count == points.count * 3
        let nFrames = max(1, Set(frameIndex).count)
        let need = min(2, nFrames)
        let inv = 1 / options.cloudVoxelM
        var slot: [VoxelKey: Int] = [:]
        slot.reserveCapacity(points.count / 2)
        var accs: [Acc] = []
        accs.reserveCapacity(points.count / 2)
        for (i, p) in points.enumerated() {
            let f = frameIndex.isEmpty ? 0 : frameIndex[i]
            let key = VoxelKey(
                x: Int32((p.x * inv).rounded(.down)), y: Int32((p.y * inv).rounded(.down)), z: Int32((p.z * inv).rounded(.down))
            )
            let c = hasColor
                ? SIMD3<Float>(Float(colors[i * 3]), Float(colors[i * 3 + 1]), Float(colors[i * 3 + 2])) / 255
                : SIMD3<Float>(repeating: 0)
            if let j = slot[key] {
                accs[j].p += p
                accs[j].c += c
                accs[j].n += 1
                if accs[j].last != f { accs[j].last = f; accs[j].frames += 1 }
            } else {
                slot[key] = accs.count
                accs.append(Acc(p: p, c: c, n: 1, last: f, frames: 1))
            }
        }
        // Recordings whose frames were already de-duplicated on the device have almost no
        // voxel seen twice; the agreement rule would empty them, so it is waived there.
        let agreed = accs.reduce(0) { $0 + ($1.frames >= need ? 1 : 0) }
        let minFrames = agreed * 10 >= accs.count * 3 ? need : 1

        // Drop lone specks: a point stays when its 8 mm neighbourhood (3×3×3 cells) holds
        // a handful of others.
        let coarse = 1 / Float(0.008)
        func coarseKey(_ p: SIMD3<Float>) -> VoxelKey {
            VoxelKey(x: Int32((p.x * coarse).rounded(.down)), y: Int32((p.y * coarse).rounded(.down)), z: Int32((p.z * coarse).rounded(.down)))
        }
        var density: [VoxelKey: Int32] = [:]
        for a in accs where a.frames >= minFrames { density[coarseKey(a.p / a.n), default: 0] += 1 }

        var out = Cloud()
        out.points.reserveCapacity(accs.count)
        if hasColor { out.colors.reserveCapacity(accs.count) }
        for a in accs where a.frames >= minFrames {
            let p = a.p / a.n
            let k = coarseKey(p)
            var near: Int32 = 0
            for dx in Int32(-1)...1 { for dy in Int32(-1)...1 { for dz in Int32(-1)...1 {
                near += density[VoxelKey(x: k.x + dx, y: k.y + dy, z: k.z + dz)] ?? 0
            } } }
            if near < 6 { continue }
            out.points.append(p)
            if hasColor { out.colors.append(a.c / a.n) }
        }
        return out
    }

    // MARK: - Signed-distance volume

    /// A truncated signed-distance grid: each depth sample updates the voxels along its
    /// camera ray with their distance to the sample, positive in front of the surface.
    final class Volume {
        let origin: SIMD3<Float>
        let voxel: Float
        let nx: Int, ny: Int, nz: Int
        let frontVoxels: Int, backVoxels: Int
        let hasColor: Bool
        let sd: UnsafeMutablePointer<Float>
        let wt: UnsafeMutablePointer<Float>
        let lastFrame: UnsafeMutablePointer<UInt8>
        let frames: UnsafeMutablePointer<UInt8>
        let cr: UnsafeMutablePointer<Float>
        let cg: UnsafeMutablePointer<Float>
        let cb: UnsafeMutablePointer<Float>
        let cw: UnsafeMutablePointer<Float>
        /// Per voxel, how many rays passed through it on their way to a surface further on
        /// (saturating) — proof that it is empty space. Only kept when `carves`.
        let seenEmpty: UnsafeMutablePointer<UInt8>
        let carves: Bool
        private(set) var frameSet = Set<UInt8>()

        var count: Int { nx * ny * nz }

        /// Covers `lo…hi` plus the truncation band; the voxel grows until it fits `maxVoxels`.
        init(lo: SIMD3<Float>, hi: SIMD3<Float>, voxel requested: Float, frontVoxels: Int, backVoxels: Int, maxVoxels: Int, hasColor: Bool, carves: Bool = false) {
            var voxel = requested
            var nx = 0, ny = 0, nz = 0
            var origin = lo
            while true {
                let pad = voxel * Float(max(frontVoxels, backVoxels) + 2)
                origin = lo - SIMD3<Float>(repeating: pad)
                let ext = (hi - lo) + SIMD3<Float>(repeating: 2 * pad)
                nx = Int((ext.x / voxel).rounded(.up)) + 1
                ny = Int((ext.y / voxel).rounded(.up)) + 1
                nz = Int((ext.z / voxel).rounded(.up)) + 1
                if nx * ny * nz <= maxVoxels { break }
                voxel *= 1.1
            }
            self.origin = origin
            self.voxel = voxel
            self.nx = nx; self.ny = ny; self.nz = nz
            self.frontVoxels = frontVoxels
            self.backVoxels = backVoxels
            self.hasColor = hasColor
            let n = nx * ny * nz
            sd = .allocate(capacity: n); sd.initialize(repeating: 0, count: n)
            wt = .allocate(capacity: n); wt.initialize(repeating: 0, count: n)
            lastFrame = .allocate(capacity: n); lastFrame.initialize(repeating: 255, count: n)
            frames = .allocate(capacity: n); frames.initialize(repeating: 0, count: n)
            let cn = hasColor ? n : 1
            cr = .allocate(capacity: cn); cr.initialize(repeating: 0, count: cn)
            cg = .allocate(capacity: cn); cg.initialize(repeating: 0, count: cn)
            cb = .allocate(capacity: cn); cb.initialize(repeating: 0, count: cn)
            cw = .allocate(capacity: cn); cw.initialize(repeating: 0, count: cn)
            self.carves = carves
            let en = carves ? n : 1
            seenEmpty = .allocate(capacity: en); seenEmpty.initialize(repeating: 0, count: en)
        }

        deinit {
            sd.deallocate(); wt.deallocate(); lastFrame.deallocate(); frames.deallocate()
            cr.deallocate(); cg.deallocate(); cb.deallocate(); cw.deallocate()
            seenEmpty.deallocate()
        }

        /// Adds one depth sample `p` seen from `cam`.
        func integrate(_ p: SIMD3<Float>, cam: SIMD3<Float>, frame f: UInt8, rgb: SIMD3<Float>) {
            let toPoint = p - cam
            let dist = simd_length(toPoint)
            guard dist > 0.02 else { return }
            let dir = toPoint / dist
            frameSet.insert(f)
            let inv = 1 / voxel
            let sxy = nx * ny
            let truncFront = Float(frontVoxels) * voxel
            let truncBack = Float(backVoxels) * voxel
            if carves {
                // Walk back towards the camera: the ray crossed these voxels without hitting anything.
                let reach = min(dist - 0.02, 0.25)
                var along = 1.5 * voxel
                while along < reach {
                    let g = (p - dir * along - origin) * inv
                    let ix = Int(g.x.rounded()), iy = Int(g.y.rounded()), iz = Int(g.z.rounded())
                    if ix < 0 || iy < 0 || iz < 0 || ix >= nx || iy >= ny || iz >= nz { break }
                    let idx = ix + iy * nx + iz * sxy
                    if seenEmpty[idx] < 255 { seenEmpty[idx] += 1 }
                    along += voxel
                }
            }
            for step in -backVoxels...frontVoxels {
                // step > 0 is in front of the surface (towards the camera).
                let q = p - dir * (Float(step) * voxel)
                let g = (q - origin) * inv
                let ix = Int(g.x.rounded(.down)), iy = Int(g.y.rounded(.down)), iz = Int(g.z.rounded(.down))
                guard ix >= 0, iy >= 0, iz >= 0, ix + 1 < nx, iy + 1 < ny, iz + 1 < nz else { continue }
                let fx = g.x - Float(ix), fy = g.y - Float(iy), fz = g.z - Float(iz)
                let nearSurface = abs(step) <= 1
                for corner in 0..<8 {
                    let dx = corner & 1, dy = (corner >> 1) & 1, dz = (corner >> 2) & 1
                    let w = (dx == 1 ? fx : 1 - fx) * (dy == 1 ? fy : 1 - fy) * (dz == 1 ? fz : 1 - fz)
                    if w <= 0.001 { continue }
                    let cxp = origin + SIMD3<Float>(Float(ix + dx), Float(iy + dy), Float(iz + dz)) * voxel
                    let d = min(truncFront, max(-truncBack, simd_dot(p - cxp, dir)))
                    let idx = (ix + dx) + (iy + dy) * nx + (iz + dz) * sxy
                    sd[idx] += w * d
                    wt[idx] += w
                    if lastFrame[idx] != f {
                        lastFrame[idx] = f
                        if frames[idx] < 255 { frames[idx] += 1 }
                    }
                    if hasColor, nearSurface {
                        cr[idx] += w * rgb.x
                        cg[idx] += w * rgb.y
                        cb[idx] += w * rgb.z
                        cw[idx] += w
                    }
                }
            }
        }

        /// Signed distance and its gradient (pointing into free space) at `p`, or `nil`
        /// where the volume has no data or the distance is saturated.
        func sample(_ p: SIMD3<Float>) -> (d: Float, gradient: SIMD3<Float>)? {
            let g = (p - origin) / voxel
            let ix = Int(g.x.rounded(.down)), iy = Int(g.y.rounded(.down)), iz = Int(g.z.rounded(.down))
            guard ix >= 0, iy >= 0, iz >= 0, ix + 1 < nx, iy + 1 < ny, iz + 1 < nz else { return nil }
            let fx = g.x - Float(ix), fy = g.y - Float(iy), fz = g.z - Float(iz)
            let base = ix + iy * nx + iz * nx * ny
            var v = [Float](repeating: 0, count: 8)
            for c in 0..<8 {
                let idx = base + (c & 1) + ((c >> 1) & 1) * nx + ((c >> 2) & 1) * nx * ny
                if wt[idx] < 0.3 { return nil }
                v[c] = sd[idx] / wt[idx]
            }
            // Trilinear interpolation and its analytic gradient.
            let c00 = v[0] + (v[1] - v[0]) * fx, c10 = v[2] + (v[3] - v[2]) * fx
            let c01 = v[4] + (v[5] - v[4]) * fx, c11 = v[6] + (v[7] - v[6]) * fx
            let c0 = c00 + (c10 - c00) * fy, c1 = c01 + (c11 - c01) * fy
            let d = c0 + (c1 - c0) * fz
            let limit = Float(min(frontVoxels, backVoxels)) * voxel * 0.92
            if abs(d) > limit { return nil }
            let gx = ((v[1] - v[0]) * (1 - fy) + (v[3] - v[2]) * fy) * (1 - fz) + ((v[5] - v[4]) * (1 - fy) + (v[7] - v[6]) * fy) * fz
            let gy = (c10 - c00) * (1 - fz) + (c11 - c01) * fz
            let gz = c1 - c0
            let grad = SIMD3<Float>(gx, gy, gz)
            let len = simd_length(grad)
            guard len > 0.3 * voxel else { return nil }
            return (d, grad / len)
        }
    }

    // MARK: - Frame registration

    /// Contiguous runs of one frame index.
    static func frameRanges(_ frameIndex: [UInt8]) -> [(frame: UInt8, range: Range<Int>)] {
        var out: [(UInt8, Range<Int>)] = []
        var start = 0
        for i in 1...max(1, frameIndex.count) where i == frameIndex.count || frameIndex[i] != frameIndex[start] {
            if start < frameIndex.count { out.append((frameIndex[start], start..<i)) }
            start = i
        }
        return out
    }

    /// Moves each frame's samples (and camera) by a small rigid correction so the frames
    /// agree with each other, and returns the correction per frame index (model frame).
    ///
    /// Pass 1 builds a coarse volume frame by frame, aligning every new frame to what is
    /// already there; pass 2 re-aligns every frame to the volume of all of them. Alignment
    /// is point-to-surface on the signed distance, pulled back towards the ARKit pose so
    /// directions the shape does not pin down (sliding along the floor) stay put.
    @discardableResult
    static func registerFrames(
        points: inout [SIMD3<Float>], frameIndex: [UInt8],
        cameraPositions: inout [Int: SIMD3<Float>], options: Options
    ) -> [Int: simd_float4x4] {
        let ranges = frameRanges(frameIndex).filter { cameraPositions[Int($0.frame)] != nil && $0.range.count >= 200 }
        guard ranges.count >= 3 else { return [:] }
        var lo = points[0], hi = points[0]
        for p in points { lo = simd_min(lo, p); hi = simd_max(hi, p) }
        let original = points
        let originalCams = cameraPositions
        var total: [Int: simd_float4x4] = [:]

        func makeVolume() -> Volume {
            Volume(lo: lo, hi: hi, voxel: options.registrationVoxelM, frontVoxels: 4, backVoxels: 4,
                   maxVoxels: 1_500_000, hasColor: false)
        }
        func integrate(_ volume: Volume, _ r: (frame: UInt8, range: Range<Int>)) {
            guard let cam = cameraPositions[Int(r.frame)] else { return }
            for i in r.range { volume.integrate(points[i], cam: cam, frame: r.frame, rgb: .zero) }
        }
        func align(_ r: (frame: UInt8, range: Range<Int>), to volume: Volume) {
            let f = Int(r.frame)
            guard let correction = alignFrame(
                Array(original[r.range]), start: total[f] ?? matrix_identity_float4x4, to: volume, options: options
            ) else { return }
            total[f] = correction
            for i in r.range { points[i] = apply(correction, original[i]) }
            if let cam = originalCams[f] { cameraPositions[f] = apply(correction, cam) }
        }

        let sequential = makeVolume()
        for (n, r) in ranges.enumerated() {
            if n > 0 { align(r, to: sequential) }
            integrate(sequential, r)
        }
        let all = makeVolume()
        for r in ranges { integrate(all, r) }
        for r in ranges { align(r, to: all) }
        return total
    }

    static func apply(_ m: simd_float4x4, _ p: SIMD3<Float>) -> SIMD3<Float> {
        let v = m * SIMD4<Float>(p, 1)
        return SIMD3<Float>(v.x, v.y, v.z)
    }

    /// Rigid correction that best lays `frame` (uncorrected samples) on the volume's zero
    /// surface, starting from `start`. `nil` when there is too little overlap or the answer
    /// strays further from the ARKit pose than is believable.
    static func alignFrame(
        _ frame: [SIMD3<Float>], start: simd_float4x4, to volume: Volume, options: Options
    ) -> simd_float4x4? {
        var centroid = SIMD3<Float>(repeating: 0)
        for p in frame { centroid += p }
        centroid /= Float(frame.count)
        // Correction = rotate about the frame's centroid, then translate.
        var rotation = simd_quatf(simd_float3x3(
            SIMD3<Float>(start.columns.0.x, start.columns.0.y, start.columns.0.z),
            SIMD3<Float>(start.columns.1.x, start.columns.1.y, start.columns.1.z),
            SIMD3<Float>(start.columns.2.x, start.columns.2.y, start.columns.2.z)
        ))
        var translation = apply(start, centroid) - centroid
        let step = max(1, frame.count / 4000)
        // Priors: the ARKit pose is good to about 15 mm and 1.5°, a depth sample to about 3 mm.
        let priorT: Double = 0.04, priorR: Double = 0.0133

        for _ in 0..<options.registrationIterations {
            var h = [Double](repeating: 0, count: 36)
            var g = [Double](repeating: 0, count: 6)
            var n = 0
            var i = 0
            while i < frame.count {
                let rel = rotation.act(frame[i] - centroid)
                let p = rel + centroid + translation
                i += step
                guard let s = volume.sample(p) else { continue }
                let jw = simd_cross(rel, s.gradient)
                let j = [Double(jw.x), Double(jw.y), Double(jw.z), Double(s.gradient.x), Double(s.gradient.y), Double(s.gradient.z)]
                // Down-weight large residuals (other surfaces, a moved leg).
                let w = Double(1 / (1 + (s.d / 0.006) * (s.d / 0.006)))
                for a in 0..<6 {
                    g[a] += w * j[a] * Double(s.d)
                    for b in 0..<6 { h[a * 6 + b] += w * j[a] * j[b] }
                }
                n += 1
            }
            guard n >= 300 else { return nil }
            let axisAngle = rotation.angle == 0 ? SIMD3<Float>(repeating: 0) : rotation.axis * rotation.angle
            let prior = [Double(axisAngle.x), Double(axisAngle.y), Double(axisAngle.z),
                         Double(translation.x), Double(translation.y), Double(translation.z)]
            for a in 0..<6 {
                let lambda = Double(n) * (a < 3 ? priorR : priorT)
                h[a * 6 + a] += lambda
                g[a] += lambda * prior[a]
            }
            guard let delta = solve6(h, g.map { -$0 }) else { return nil }
            let w = SIMD3<Float>(Float(delta[0]), Float(delta[1]), Float(delta[2]))
            let angle = simd_length(w)
            if angle > 1e-9 { rotation = simd_normalize(simd_quatf(angle: angle, axis: w / angle) * rotation) }
            translation += SIMD3<Float>(Float(delta[3]), Float(delta[4]), Float(delta[5]))
            if angle < 2e-4, simd_length(SIMD3<Float>(Float(delta[3]), Float(delta[4]), Float(delta[5]))) < 1e-4 { break }
        }
        guard simd_length(translation) <= options.maxCorrectionM, abs(rotation.angle) <= options.maxCorrectionRad else { return nil }
        let r = simd_float3x3(rotation)
        let t = centroid + translation - r * centroid
        return simd_float4x4(SIMD4<Float>(r.columns.0, 0), SIMD4<Float>(r.columns.1, 0), SIMD4<Float>(r.columns.2, 0), SIMD4<Float>(t, 1))
    }

    /// Solves the 6×6 system `a·x = b` by Gaussian elimination with partial pivoting.
    static func solve6(_ a: [Double], _ b: [Double]) -> [Double]? {
        var m = a, v = b
        for col in 0..<6 {
            var pivot = col
            for row in (col + 1)..<6 where abs(m[row * 6 + col]) > abs(m[pivot * 6 + col]) { pivot = row }
            if abs(m[pivot * 6 + col]) < 1e-12 { return nil }
            if pivot != col {
                for k in 0..<6 { m.swapAt(col * 6 + k, pivot * 6 + k) }
                v.swapAt(col, pivot)
            }
            for row in (col + 1)..<6 {
                let f = m[row * 6 + col] / m[col * 6 + col]
                if f == 0 { continue }
                for k in col..<6 { m[row * 6 + k] -= f * m[col * 6 + k] }
                v[row] -= f * v[col]
            }
        }
        var x = [Double](repeating: 0, count: 6)
        for row in stride(from: 5, through: 0, by: -1) {
            var sum = v[row]
            for k in (row + 1)..<6 { sum -= m[row * 6 + k] * x[k] }
            x[row] = sum / m[row * 6 + row]
        }
        return x
    }

    // MARK: - Mesh: surface extraction

    /// Fuses the samples into a `Volume` and extracts its zero surface with one vertex per
    /// crossed cell ("surface nets").
    static func reconstructMesh(
        points: [SIMD3<Float>], colors: [UInt8], frameIndex: [UInt8],
        cameraPositions: [Int: SIMD3<Float>], options: Options
    ) -> Mesh {
        guard let volume = fuseVolume(
            points: points, colors: colors, frameIndex: frameIndex, cameraPositions: cameraPositions, options: options
        ) else { return Mesh() }
        return extractSurface(
            volume, minFrames: UInt8(max(1, min(options.minFrames, volume.frameSet.count / 3))),
            minComponentShare: options.minComponentShare, smoothIterations: options.smoothIterations
        )
    }

    static func fuseVolume(
        points: [SIMD3<Float>], colors: [UInt8], frameIndex: [UInt8],
        cameraPositions: [Int: SIMD3<Float>], options: Options
    ) -> Volume? {
        guard !points.isEmpty else { return nil }
        let hasColor = colors.count == points.count * 3

        var lo = points[0], hi = points[0]
        for p in points { lo = simd_min(lo, p); hi = simd_max(hi, p) }
        let volume = Volume(
            lo: lo, hi: hi, voxel: options.meshVoxelM, frontVoxels: options.truncFrontVoxels,
            backVoxels: options.truncBackVoxels, maxVoxels: options.maxVoxels, hasColor: hasColor, carves: true
        )
        for (i, p) in points.enumerated() {
            let f: UInt8 = frameIndex.isEmpty ? 0 : frameIndex[i]
            // Without a pose assume the camera looked straight down.
            let cam = cameraPositions[Int(f)] ?? (p + SIMD3<Float>(0, 0.4, 0))
            let rgb = hasColor
                ? SIMD3<Float>(Float(colors[i * 3]), Float(colors[i * 3 + 1]), Float(colors[i * 3 + 2])) / 255
                : SIMD3<Float>(repeating: 0)
            volume.integrate(p, cam: cam, frame: f, rgb: rgb)
        }
        return volume
    }

    /// The volume's zero surface. A voxel counts when `minFrames` frames saw it.
    static func extractSurface(
        _ volume: Volume, minFrames need: UInt8, minComponentShare: Float, smoothIterations: Int
    ) -> Mesh {
        let hasColor = volume.hasColor
        let nx = volume.nx, ny = volume.ny, nz = volume.nz, sxy = nx * ny
        let origin = volume.origin, voxel = volume.voxel
        let sd = volume.sd, wt = volume.wt, frames = volume.frames
        let cr = volume.cr, cg = volume.cg, cb = volume.cb, cw = volume.cw

        @inline(__always) func valid(_ idx: Int) -> Bool { frames[idx] >= need && wt[idx] > 0.3 }
        @inline(__always) func value(_ idx: Int) -> Float { sd[idx] / wt[idx] }

        // One vertex per cell whose corners straddle the surface.
        let cnx = nx - 1, cny = ny - 1, cnz = nz - 1
        let cellCount = cnx * cny * cnz
        let vertexOf = UnsafeMutablePointer<Int32>.allocate(capacity: cellCount)
        vertexOf.initialize(repeating: -1, count: cellCount)
        defer { vertexOf.deallocate() }

        var mesh = Mesh()
        let edges: [(Int, Int)] = [
            (0, 1), (2, 3), (4, 5), (6, 7), (0, 2), (1, 3), (4, 6), (5, 7), (0, 4), (1, 5), (2, 6), (3, 7),
        ]
        var vals = [Float](repeating: 0, count: 8)
        var idxs = [Int](repeating: 0, count: 8)
        for k in 0..<cnz {
            for j in 0..<cny {
                for i in 0..<cnx {
                    let base = i + j * nx + k * sxy
                    if !valid(base) { continue }
                    var ok = true
                    var mask = 0
                    for c in 0..<8 {
                        let idx = base + (c & 1) + ((c >> 1) & 1) * nx + ((c >> 2) & 1) * sxy
                        if !valid(idx) { ok = false; break }
                        idxs[c] = idx
                        vals[c] = value(idx)
                        if vals[c] < 0 { mask |= 1 << c }
                    }
                    if !ok || mask == 0 || mask == 255 { continue }
                    var sum = SIMD3<Float>(repeating: 0)
                    var n: Float = 0
                    for (a, b) in edges where (vals[a] < 0) != (vals[b] < 0) {
                        let t = vals[a] / (vals[a] - vals[b])
                        let pa = SIMD3<Float>(Float(a & 1), Float((a >> 1) & 1), Float((a >> 2) & 1))
                        let pb = SIMD3<Float>(Float(b & 1), Float((b >> 1) & 1), Float((b >> 2) & 1))
                        sum += pa + (pb - pa) * t
                        n += 1
                    }
                    let local = sum / n
                    vertexOf[i + j * cnx + k * cnx * cny] = Int32(mesh.positions.count)
                    mesh.positions.append(origin + (SIMD3<Float>(Float(i), Float(j), Float(k)) + local) * voxel)
                    if hasColor {
                        var c = SIMD3<Float>(repeating: 0)
                        var w: Float = 0
                        for idx in idxs where cw[idx] > 0 {
                            c += SIMD3<Float>(cr[idx], cg[idx], cb[idx])
                            w += cw[idx]
                        }
                        mesh.colors.append(w > 0 ? c / w : SIMD3<Float>(repeating: 0.5))
                    }
                }
            }
        }

        // One quad per grid edge that crosses the surface, joining the four cells around it.
        @inline(__always) func cellVertex(_ i: Int, _ j: Int, _ k: Int) -> Int32 {
            if i < 0 || j < 0 || k < 0 || i >= cnx || j >= cny || k >= cnz { return -1 }
            return vertexOf[i + j * cnx + k * cnx * cny]
        }
        func quad(_ a: Int32, _ b: Int32, _ c: Int32, _ d: Int32, flip: Bool) {
            guard a >= 0, b >= 0, c >= 0, d >= 0 else { return }
            let (p, q, r, s) = flip ? (d, c, b, a) : (a, b, c, d)
            mesh.triangles.append(contentsOf: [UInt32(p), UInt32(q), UInt32(r), UInt32(p), UInt32(r), UInt32(s)])
        }
        for k in 0..<nz {
            for j in 0..<ny {
                for i in 0..<nx {
                    let a = i + j * nx + k * sxy
                    if !valid(a) { continue }
                    let va = value(a)
                    // Winding is counter-clockwise seen from the positive (free-space) side.
                    if i + 1 < nx, valid(a + 1) {
                        let vb = value(a + 1)
                        if (va < 0) != (vb < 0) {
                            quad(cellVertex(i, j - 1, k - 1), cellVertex(i, j, k - 1),
                                 cellVertex(i, j, k), cellVertex(i, j - 1, k), flip: vb < 0)
                        }
                    }
                    if j + 1 < ny, valid(a + nx) {
                        let vb = value(a + nx)
                        if (va < 0) != (vb < 0) {
                            quad(cellVertex(i - 1, j, k - 1), cellVertex(i - 1, j, k),
                                 cellVertex(i, j, k), cellVertex(i, j, k - 1), flip: vb < 0)
                        }
                    }
                    if k + 1 < nz, valid(a + sxy) {
                        let vb = value(a + sxy)
                        if (va < 0) != (vb < 0) {
                            quad(cellVertex(i - 1, j - 1, k), cellVertex(i, j - 1, k),
                                 cellVertex(i, j, k), cellVertex(i - 1, j, k), flip: vb < 0)
                        }
                    }
                }
            }
        }

        dropSmallComponents(&mesh, minShare: minComponentShare)
        smooth(&mesh, iterations: smoothIterations)
        computeNormals(&mesh)
        return mesh
    }

    // MARK: - Foot-only solid

    /// Rewrites the volume into a closed solid of just the foot, ready for `extractSurface`
    /// with `minFrames: 0`:
    ///
    ///   * everything outside the foot's footprint (grown by `footMarginM`) becomes empty,
    ///     which removes the floor around it, the other foot and anything else in view;
    ///   * inside the footprint, voxels the scan has no surface data for are empty where
    ///     camera rays were seen to pass through and solid otherwise, so the inside of the
    ///     foot and its unseen sides close up instead of leaving holes;
    ///   * a flat cut just above the floor makes the sole, and another at `footTopM` caps
    ///     the leg.
    ///
    /// `footPoints` are the locked-on foot cluster in the model frame (Y up, floor at 0).
    static func solidifyFoot(
        _ volume: Volume, minFrames need: UInt8, footPoints: [SIMD3<Float>], allPoints: [SIMD3<Float>], options: Options
    ) {
        let nx = volume.nx, ny = volume.ny, nz = volume.nz, sxy = nx * ny
        let voxel = volume.voxel, origin = volume.origin
        let sd = volume.sd, wt = volume.wt, frames = volume.frames
        let full = Float(min(volume.frontVoxels, volume.backVoxels)) * voxel

        var mask = [Bool](repeating: false, count: nx * nz)
        let reach = Int((options.footMarginM / voxel).rounded(.up))
        for p in footPoints {
            let ci = Int(((p.x - origin.x) / voxel).rounded()), ck = Int(((p.z - origin.z) / voxel).rounded())
            for dk in -reach...reach {
                for di in -reach...reach where di * di + dk * dk <= reach * reach {
                    let i = ci + di, k = ck + dk
                    if i >= 0, k >= 0, i < nx, k < nz { mask[i + k * nx] = true }
                }
            }
        }

        // The lock-on only holds points low on the foot, so under the leg it is a ring around
        // an empty middle. Add the leg's cross-section: the convex hull of the samples in
        // the ankle slice that stand on (or right beside) the footprint.
        var near = [Bool](repeating: false, count: nx * nz)
        let nearReach = Int((0.015 / voxel).rounded(.up))
        for k in 0..<nz {
            for i in 0..<nx where mask[i + k * nx] {
                for dk in -nearReach...nearReach {
                    for di in -nearReach...nearReach {
                        let a = i + di, b = k + dk
                        if a >= 0, b >= 0, a < nx, b < nz { near[a + b * nx] = true }
                    }
                }
            }
        }
        var slice = Set<SIMD2<Int32>>()
        for p in allPoints where p.y > 0.05 && p.y < options.footTopM {
            let i = Int(((p.x - origin.x) / voxel).rounded()), k = Int(((p.z - origin.z) / voxel).rounded())
            if i >= 0, k >= 0, i < nx, k < nz, near[i + k * nx] { slice.insert(SIMD2<Int32>(Int32(i), Int32(k))) }
        }
        let hull = convexHull(Array(slice))
        if hull.count >= 3 {
            let xs = hull.map { Int($0.x) }, zs = hull.map { Int($0.y) }
            for k in zs.min()!...zs.max()! {
                for i in xs.min()!...xs.max()! where !mask[i + k * nx] {
                    var insideHull = true
                    for e in 0..<hull.count {
                        let a = hull[e], b = hull[(e + 1) % hull.count]
                        let cross = Int(b.x - a.x) * (k - Int(a.y)) - Int(b.y - a.y) * (i - Int(a.x))
                        if cross < 0 { insideHull = false; break }
                    }
                    if insideHull { mask[i + k * nx] = true }
                }
            }
        }

        for k in 0..<nz {
            for i in 0..<nx {
                let inside = mask[i + k * nx]
                for j in 0..<ny {
                    let idx = i + j * nx + k * sxy
                    let y = origin.y + Float(j) * voxel
                    var v: Float
                    if !inside {
                        v = full
                    } else if frames[idx] >= need, wt[idx] > 0.3 {
                        v = sd[idx] / wt[idx]
                    } else {
                        // No surface data here: empty if rays crossed it, otherwise solid.
                        v = volume.carves && volume.seenEmpty[idx] >= UInt8(options.footCarveRays) ? full : -full
                    }
                    v = max(v, options.footFloorCutM - y, y - options.footTopM)
                    sd[idx] = min(full, max(-full, v))
                    wt[idx] = 1
                    frames[idx] = 255
                }
            }
        }

        // Blur the field so thin flaps, spikes and the hard mask edge melt into the body.
        let n = nx * ny * nz
        let tmp = UnsafeMutablePointer<Float>.allocate(capacity: n)
        defer { tmp.deallocate() }
        for _ in 0..<options.footBlurPasses {
            for (step, len) in [(1, nx), (nx, ny), (sxy, nz)] {
                for idx in 0..<n {
                    let c = (idx / step) % len
                    let a = c > 0 ? sd[idx - step] : sd[idx]
                    let b = c < len - 1 ? sd[idx + step] : sd[idx]
                    tmp[idx] = 0.25 * a + 0.5 * sd[idx] + 0.25 * b
                }
                sd.update(from: tmp, count: n)
            }
        }
    }

    /// Convex hull of grid cells, counter-clockwise (Andrew's monotone chain).
    static func convexHull(_ cells: [SIMD2<Int32>]) -> [SIMD2<Int32>] {
        let pts = cells.sorted { $0.x != $1.x ? $0.x < $1.x : $0.y < $1.y }
        guard pts.count >= 3 else { return pts }
        func cross(_ o: SIMD2<Int32>, _ a: SIMD2<Int32>, _ b: SIMD2<Int32>) -> Int {
            Int(a.x - o.x) * Int(b.y - o.y) - Int(a.y - o.y) * Int(b.x - o.x)
        }
        var lower: [SIMD2<Int32>] = []
        for p in pts {
            while lower.count >= 2, cross(lower[lower.count - 2], lower[lower.count - 1], p) <= 0 { lower.removeLast() }
            lower.append(p)
        }
        var upper: [SIMD2<Int32>] = []
        for p in pts.reversed() {
            while upper.count >= 2, cross(upper[upper.count - 2], upper[upper.count - 1], p) <= 0 { upper.removeLast() }
            upper.append(p)
        }
        return Array(lower.dropLast() + upper.dropLast())
    }

    /// The foot on its own as a smooth closed mesh (no colour), centred over the origin.
    /// Empty when nothing usable comes out.
    static func footMesh(
        _ volume: Volume, minFrames: UInt8, footPoints: [SIMD3<Float>], allPoints: [SIMD3<Float>], options: Options
    ) -> Mesh {
        guard footPoints.count >= 50 else { return Mesh() }
        solidifyFoot(volume, minFrames: minFrames, footPoints: footPoints, allPoints: allPoints, options: options)
        var mesh = extractSurface(volume, minFrames: 0, minComponentShare: 1, smoothIterations: options.footSmoothIterations)
        guard mesh.triangles.count >= 300, var lo = mesh.positions.first else { return Mesh() }
        var hi = lo
        for p in mesh.positions { lo = simd_min(lo, p); hi = simd_max(hi, p) }
        let shift = SIMD3<Float>((lo.x + hi.x) / 2, 0, (lo.z + hi.z) / 2)
        for i in mesh.positions.indices { mesh.positions[i] -= shift }
        mesh.colors = []
        mesh.plainTriangles = mesh.triangles
        return mesh
    }

    // MARK: - Mesh clean-up

    /// Removes islands (floating specks from depth noise) and any vertex left unused.
    static func dropSmallComponents(_ mesh: inout Mesh, minShare: Float) {
        let n = mesh.positions.count
        guard n > 0 else { return }
        var parent = [Int32](0..<Int32(n))
        func find(_ x: Int32) -> Int32 {
            var r = x
            while parent[Int(r)] != r { r = parent[Int(r)] }
            var c = x
            while parent[Int(c)] != r { let nxt = parent[Int(c)]; parent[Int(c)] = r; c = nxt }
            return r
        }
        var t = 0
        while t + 2 < mesh.triangles.count {
            let a = find(Int32(mesh.triangles[t]))
            for o in 1...2 {
                let b = find(Int32(mesh.triangles[t + o]))
                if a != b { parent[Int(b)] = a }
            }
            t += 3
        }
        var size = [Int32: Int]()
        var used = [Bool](repeating: false, count: n)
        for v in mesh.triangles { used[Int(v)] = true }
        for v in 0..<n where used[v] { size[find(Int32(v)), default: 0] += 1 }
        let largest = size.values.max() ?? 0
        let keepMin = max(30, Int(Float(largest) * minShare))

        var remap = [Int32](repeating: -1, count: n)
        var positions: [SIMD3<Float>] = []
        var colors: [SIMD3<Float>] = []
        for v in 0..<n where used[v] && (size[find(Int32(v))] ?? 0) >= keepMin {
            remap[v] = Int32(positions.count)
            positions.append(mesh.positions[v])
            if !mesh.colors.isEmpty { colors.append(mesh.colors[v]) }
        }
        var triangles: [UInt32] = []
        triangles.reserveCapacity(mesh.triangles.count)
        t = 0
        while t + 2 < mesh.triangles.count {
            let a = remap[Int(mesh.triangles[t])], b = remap[Int(mesh.triangles[t + 1])], c = remap[Int(mesh.triangles[t + 2])]
            if a >= 0, b >= 0, c >= 0, a != b, b != c, a != c {
                triangles.append(contentsOf: [UInt32(a), UInt32(b), UInt32(c)])
            }
            t += 3
        }
        mesh.positions = positions
        mesh.colors = colors
        mesh.triangles = triangles
    }

    /// Taubin smoothing: takes out depth-noise ripples without shrinking the shape.
    static func smooth(_ mesh: inout Mesh, iterations: Int) {
        let n = mesh.positions.count
        guard n > 0, iterations > 0 else { return }
        func pass(_ factor: Float) {
            var sum = [SIMD3<Float>](repeating: .zero, count: n)
            var cnt = [Float](repeating: 0, count: n)
            var t = 0
            while t + 2 < mesh.triangles.count {
                let a = Int(mesh.triangles[t]), b = Int(mesh.triangles[t + 1]), c = Int(mesh.triangles[t + 2])
                let pa = mesh.positions[a], pb = mesh.positions[b], pc = mesh.positions[c]
                sum[a] += pb + pc; cnt[a] += 2
                sum[b] += pa + pc; cnt[b] += 2
                sum[c] += pa + pb; cnt[c] += 2
                t += 3
            }
            for v in 0..<n where cnt[v] > 0 {
                mesh.positions[v] += (sum[v] / cnt[v] - mesh.positions[v]) * factor
            }
        }
        for _ in 0..<iterations {
            pass(0.5)
            pass(-0.53)
        }
    }

    static func computeNormals(_ mesh: inout Mesh) {
        var normals = [SIMD3<Float>](repeating: .zero, count: mesh.positions.count)
        var t = 0
        while t + 2 < mesh.triangles.count {
            let a = Int(mesh.triangles[t]), b = Int(mesh.triangles[t + 1]), c = Int(mesh.triangles[t + 2])
            let fn = simd_cross(mesh.positions[b] - mesh.positions[a], mesh.positions[c] - mesh.positions[a])
            normals[a] += fn; normals[b] += fn; normals[c] += fn
            t += 3
        }
        for i in 0..<normals.count {
            let l = simd_length(normals[i])
            normals[i] = l > 0 ? normals[i] / l : SIMD3<Float>(0, 1, 0)
        }
        mesh.normals = normals
    }

    // MARK: - Colour from photos

    /// Colours a cloud that was recorded without colour by looking each point up in the
    /// keyframe photos. `sample(keyframe, uv)` returns the photo's sRGB colour at `uv`.
    /// Points no photo sees (outside it, or behind something nearer) turn grey.
    static func colorize(_ cloud: inout Cloud, keyframes: [Keyframe], sample: (Int, SIMD2<Float>) -> SIMD3<Float>?) {
        guard !keyframes.isEmpty, !cloud.points.isEmpty else { return }
        let bw = 224, bh = 168
        var colors = [SIMD3<Float>](repeating: SIMD3<Float>(repeating: 0.45), count: cloud.points.count)
        var done = [Bool](repeating: false, count: cloud.points.count)
        for (ki, kf) in keyframes.enumerated() {
            let w2c = kf.cameraTransform.inverse
            var zbuf = [Float](repeating: .greatestFiniteMagnitude, count: bw * bh)
            var proj = [(uv: SIMD2<Float>, depth: Float)?](repeating: nil, count: cloud.points.count)
            for (i, p) in cloud.points.enumerated() {
                guard let pr = project(p, worldToCamera: w2c, intrinsics: kf.intrinsics),
                      pr.uv.x >= 0, pr.uv.x <= 1, pr.uv.y >= 0, pr.uv.y <= 1 else { continue }
                proj[i] = pr
                let px = min(bw - 1, Int(pr.uv.x * Float(bw))), py = min(bh - 1, Int(pr.uv.y * Float(bh)))
                if pr.depth < zbuf[px + py * bw] { zbuf[px + py * bw] = pr.depth }
            }
            for i in 0..<cloud.points.count where !done[i] {
                guard let pr = proj[i] else { continue }
                let px = min(bw - 1, Int(pr.uv.x * Float(bw))), py = min(bh - 1, Int(pr.uv.y * Float(bh)))
                if pr.depth > zbuf[px + py * bw] + 0.012 { continue }
                if let c = sample(ki, pr.uv) { colors[i] = c; done[i] = true }
            }
        }
        cloud.colors = colors
    }

    // MARK: - Texture

    /// Where a model-frame point lands in a keyframe photo: (u, v) with (0, 0) top-left, and
    /// its distance along the view axis. `nil` behind the camera.
    static func project(_ p: SIMD3<Float>, worldToCamera: simd_float4x4, intrinsics k: SIMD4<Float>) -> (uv: SIMD2<Float>, depth: Float)? {
        let c = worldToCamera * SIMD4<Float>(p, 1)
        let depth = -c.z
        guard depth > 0.03 else { return nil }
        return (SIMD2<Float>(k.x * c.x / depth + k.z, k.y * (-c.y) / depth + k.w), depth)
    }

    /// Paints each triangle from the keyframe that sees all three corners most square-on.
    /// A corner counts as seen when it is inside the photo, faces the camera, and nothing
    /// else on the mesh sits in front of it (checked against a coarse depth image).
    static func assignTexture(_ mesh: inout Mesh, keyframes: [Keyframe], options: Options) {
        let n = mesh.positions.count
        let triCount = mesh.triangles.count / 3
        guard n > 0, triCount > 0 else { return }
        let bw = 224, bh = 168
        let occlusionSlack: Float = 0.012

        var bestScore = [Float](repeating: 0, count: triCount)
        var bestKey = [Int32](repeating: -1, count: triCount)
        var uvsPerKey: [[SIMD2<Float>]] = []

        for (ki, kf) in keyframes.enumerated() {
            let w2c = kf.cameraTransform.inverse
            let camPos = SIMD3<Float>(kf.cameraTransform.columns.3.x, kf.cameraTransform.columns.3.y, kf.cameraTransform.columns.3.z)
            var uv = [SIMD2<Float>](repeating: .zero, count: n)
            var depth = [Float](repeating: -1, count: n)
            var zbuf = [Float](repeating: .greatestFiniteMagnitude, count: bw * bh)
            for v in 0..<n {
                guard let pr = project(mesh.positions[v], worldToCamera: w2c, intrinsics: kf.intrinsics) else { continue }
                uv[v] = pr.uv
                guard pr.uv.x >= 0, pr.uv.x <= 1, pr.uv.y >= 0, pr.uv.y <= 1 else { continue }
                depth[v] = pr.depth
                let px = min(bw - 1, Int(pr.uv.x * Float(bw))), py = min(bh - 1, Int(pr.uv.y * Float(bh)))
                for oy in -1...1 {
                    for ox in -1...1 {
                        let x = px + ox, y = py + oy
                        if x < 0 || y < 0 || x >= bw || y >= bh { continue }
                        if pr.depth < zbuf[x + y * bw] { zbuf[x + y * bw] = pr.depth }
                    }
                }
            }
            var score = [Float](repeating: -1, count: n)
            for v in 0..<n where depth[v] > 0 {
                let px = min(bw - 1, Int(uv[v].x * Float(bw))), py = min(bh - 1, Int(uv[v].y * Float(bh)))
                if depth[v] > zbuf[px + py * bw] + occlusionSlack { continue }
                let cosine = simd_dot(mesh.normals[v], simd_normalize(camPos - mesh.positions[v]))
                if cosine < options.minViewCosine { continue }
                // Prefer square-on views, and the middle of the photo over its soft edges.
                let off = simd_length(uv[v] - SIMD2<Float>(0.5, 0.5))
                score[v] = cosine * (1 - 0.5 * min(1, off * 1.6))
            }
            for t in 0..<triCount {
                let a = Int(mesh.triangles[t * 3]), b = Int(mesh.triangles[t * 3 + 1]), c = Int(mesh.triangles[t * 3 + 2])
                if score[a] < 0 || score[b] < 0 || score[c] < 0 { continue }
                let s = score[a] + score[b] + score[c]
                if s > bestScore[t] { bestScore[t] = s; bestKey[t] = Int32(ki) }
            }
            uvsPerKey.append(uv)
        }

        var patches = keyframes.indices.map { Patch(keyframe: $0) }
        var localIndex = [[Int32]](repeating: [], count: keyframes.count)
        var plain: [UInt32] = []
        for t in 0..<triCount {
            let ki = Int(bestKey[t])
            if ki < 0 {
                plain.append(contentsOf: mesh.triangles[(t * 3)..<(t * 3 + 3)])
                continue
            }
            if localIndex[ki].isEmpty { localIndex[ki] = [Int32](repeating: -1, count: n) }
            for o in 0..<3 {
                let v = Int(mesh.triangles[t * 3 + o])
                if localIndex[ki][v] < 0 {
                    localIndex[ki][v] = Int32(patches[ki].positions.count)
                    patches[ki].positions.append(mesh.positions[v])
                    patches[ki].normals.append(mesh.normals[v])
                    patches[ki].uvs.append(uvsPerKey[ki][v])
                }
                patches[ki].triangles.append(UInt32(localIndex[ki][v]))
            }
        }
        mesh.patches = patches.filter { !$0.triangles.isEmpty }
        mesh.plainTriangles = plain
    }
}

extension ScanReconstruction.Input {
    /// Everything the reconstruction needs from a recorded bundle.
    init(scan: RecordedScan) {
        self.init(points: scan.points)
        frameIndex = scan.frameIndex
        colors = scan.colors
        verticalAxis = scan.meta.verticalAxis
        rawFrames = scan.meta.schemaVersion >= 2
        if let c = scan.meta.tapCenter, c.count == 3 {
            center = SIMD3<Float>(c[0], c[1], c[2])
        }
        for f in scan.meta.frames {
            if let m = f.cameraTransform, m.count == 16 {
                cameraPositions[f.index] = SIMD3<Float>(m[12], m[13], m[14])
            } else if f.attitudeQuat != nil {
                // TrueDepth points are in a gravity-aligned frame centred on the camera.
                cameraPositions[f.index] = .zero
            }
        }
        for k in scan.meta.keyframes ?? [] where k.cameraTransform.count == 16 && k.intrinsics.count == 4 {
            let m = k.cameraTransform
            keyframes.append(ScanReconstruction.Keyframe(
                cameraTransform: simd_float4x4(
                    SIMD4<Float>(m[0], m[1], m[2], m[3]), SIMD4<Float>(m[4], m[5], m[6], m[7]),
                    SIMD4<Float>(m[8], m[9], m[10], m[11]), SIMD4<Float>(m[12], m[13], m[14], m[15])
                ),
                intrinsics: SIMD4<Float>(k.intrinsics[0], k.intrinsics[1], k.intrinsics[2], k.intrinsics[3]),
                frameIndex: k.frameIndex
            ))
        }
    }
}
