import ARKit
import CoreVideo
import RealityKit
import simd
import UIKit

/// Dense samples from **LiDAR scene depth** (`ARFrame.sceneDepth` / `smoothedSceneDepth`).
/// Much higher spatial sampling than `ARMeshAnchor` scene reconstruction (room-scale mesh).
enum FootDepthSampling {

    /// One frame's depth samples. `colors` is parallel to `points` as tight sRGB r,g,b bytes
    /// (mid-grey filler when `hasColor` is false, so the arrays always line up).
    struct Samples {
        var points: [SIMD3<Float>] = []
        var colors: [UInt8] = []
        var hasColor = false
    }

    /// World-space points from the current frame’s depth map within a sphere around
    /// `centerWorld`, each with the camera colour seen at the same pixel.
    static func worldSamplesNear(
        frame: ARFrame,
        centerWorld: SIMD3<Float>,
        radiusMeters: Float,
        pixelStride: Int,
        maxPoints: Int,
        preferSmoothed: Bool = true,
        minConfidence: UInt8 = 1
    ) -> Samples {
        // Smoothed depth averages over time, which lags (ghosts) while the phone moves.
        let chosen = preferSmoothed
            ? (frame.smoothedSceneDepth ?? frame.sceneDepth)
            : (frame.sceneDepth ?? frame.smoothedSceneDepth)
        guard let depthData = chosen else { return Samples() }
        let depthMap = depthData.depthMap

        let stride = max(1, pixelStride)

        CVPixelBufferLockBaseAddress(depthMap, .readOnly)
        defer { CVPixelBufferUnlockBaseAddress(depthMap, .readOnly) }

        let width = CVPixelBufferGetWidth(depthMap)
        let height = CVPixelBufferGetHeight(depthMap)
        let format = CVPixelBufferGetPixelFormatType(depthMap)
        let bytesPerRow = CVPixelBufferGetBytesPerRow(depthMap)
        guard let base = CVPixelBufferGetBaseAddress(depthMap) else { return Samples() }

        let confMap = depthData.confidenceMap
        var confBuffer: CVPixelBuffer?
        if let cm = confMap,
           CVPixelBufferGetWidth(cm) == width,
           CVPixelBufferGetHeight(cm) == height {
            CVPixelBufferLockBaseAddress(cm, .readOnly)
            confBuffer = cm
        }
        defer {
            if let cm = confBuffer {
                CVPixelBufferUnlockBaseAddress(cm, .readOnly)
            }
        }
        let confBPR = confBuffer.map { CVPixelBufferGetBytesPerRow($0) } ?? 0

        let camera = frame.camera
        let intrin = camera.intrinsics
        let iw = Float(camera.imageResolution.width)
        let ih = Float(camera.imageResolution.height)
        let w = Float(width)
        let h = Float(height)
        let fx = intrin.columns.0.x * (w / iw)
        let fy = intrin.columns.1.y * (h / ih)
        let cx = intrin.columns.2.x * (w / iw)
        let cy = intrin.columns.2.y * (h / ih)

        // The depth map and the camera image cover the same field of view, so a depth pixel
        // maps to the image by plain scaling.
        let image = frame.capturedImage
        let colorReader = YCbCrReader(image)
        defer { colorReader?.unlock() }

        var out = Samples()
        out.hasColor = colorReader != nil
        out.points.reserveCapacity(min(maxPoints, width * height / max(stride * stride, 1)))
        out.colors.reserveCapacity(out.points.capacity * 3)

        for y in Swift.stride(from: 0, to: height, by: stride) {
            for x in Swift.stride(from: 0, to: width, by: stride) {
                if out.points.count >= maxPoints { return out }

                if let cm = confBuffer {
                    let coff = y * confBPR + x
                    let cptr = CVPixelBufferGetBaseAddress(cm)!.advanced(by: coff).assumingMemoryBound(to: UInt8.self)
                    if cptr.pointee < minConfidence { continue }
                }

                guard let d = readDepth(
                    x: x, y: y, base: base, bytesPerRow: bytesPerRow, format: format
                ), d.isFinite, d > 0.04, d < 5.0 else { continue }

                let xf = Float(x)
                let yf = Float(y)
                let xCam = (xf - cx) / fx * d
                let yCam = -(yf - cy) / fy * d
                let world = camera.transform * SIMD4<Float>(xCam, yCam, -d, 1)
                let p = SIMD3<Float>(world.x, world.y, world.z)
                if simd_distance(p, centerWorld) <= radiusMeters {
                    out.points.append(p)
                    let rgb = colorReader?.rgb(u: (xf + 0.5) / w, v: (yf + 0.5) / h) ?? (127, 127, 127)
                    out.colors.append(rgb.0)
                    out.colors.append(rgb.1)
                    out.colors.append(rgb.2)
                }
            }
        }
        return out
    }

    /// Reads sRGB colours out of ARKit's bi-planar YCbCr camera image (BT.601, as ARKit
    /// documents for `capturedImage`). Locks the buffer on init; call `unlock()` when done.
    struct YCbCrReader {
        private let buffer: CVPixelBuffer
        private let yBase: UnsafeMutableRawPointer
        private let cBase: UnsafeMutableRawPointer
        private let yBPR: Int, cBPR: Int
        private let yW: Int, yH: Int, cW: Int, cH: Int
        private let videoRange: Bool

        init?(_ buffer: CVPixelBuffer) {
            let format = CVPixelBufferGetPixelFormatType(buffer)
            guard format == kCVPixelFormatType_420YpCbCr8BiPlanarFullRange
                || format == kCVPixelFormatType_420YpCbCr8BiPlanarVideoRange,
                CVPixelBufferGetPlaneCount(buffer) >= 2 else { return nil }
            CVPixelBufferLockBaseAddress(buffer, .readOnly)
            guard let y = CVPixelBufferGetBaseAddressOfPlane(buffer, 0),
                  let c = CVPixelBufferGetBaseAddressOfPlane(buffer, 1) else {
                CVPixelBufferUnlockBaseAddress(buffer, .readOnly)
                return nil
            }
            self.buffer = buffer
            yBase = y
            cBase = c
            yBPR = CVPixelBufferGetBytesPerRowOfPlane(buffer, 0)
            cBPR = CVPixelBufferGetBytesPerRowOfPlane(buffer, 1)
            yW = CVPixelBufferGetWidthOfPlane(buffer, 0)
            yH = CVPixelBufferGetHeightOfPlane(buffer, 0)
            cW = CVPixelBufferGetWidthOfPlane(buffer, 1)
            cH = CVPixelBufferGetHeightOfPlane(buffer, 1)
            videoRange = format == kCVPixelFormatType_420YpCbCr8BiPlanarVideoRange
        }

        func unlock() {
            CVPixelBufferUnlockBaseAddress(buffer, .readOnly)
        }

        /// Colour at normalised image coordinates (origin top-left of the sensor image).
        func rgb(u: Float, v: Float) -> (UInt8, UInt8, UInt8) {
            let px = min(yW - 1, max(0, Int(u * Float(yW))))
            let py = min(yH - 1, max(0, Int(v * Float(yH))))
            let cx = min(cW - 1, px * cW / max(1, yW))
            let cy = min(cH - 1, py * cH / max(1, yH))
            let yv = yBase.advanced(by: py * yBPR + px).assumingMemoryBound(to: UInt8.self).pointee
            let cptr = cBase.advanced(by: cy * cBPR + cx * 2).assumingMemoryBound(to: UInt8.self)
            return FootDepthSampling.rgbFromYCbCr(y: yv, cb: cptr[0], cr: cptr[1], videoRange: videoRange)
        }
    }

    /// BT.601 YCbCr → sRGB bytes.
    static func rgbFromYCbCr(y: UInt8, cb: UInt8, cr: UInt8, videoRange: Bool) -> (UInt8, UInt8, UInt8) {
        var yf = Float(y)
        var cbf = Float(cb) - 128
        var crf = Float(cr) - 128
        if videoRange {
            yf = (yf - 16) * (255.0 / 219.0)
            cbf *= 255.0 / 224.0
            crf *= 255.0 / 224.0
        }
        func byte(_ x: Float) -> UInt8 { UInt8(min(255, max(0, x.rounded()))) }
        return (byte(yf + 1.402 * crf), byte(yf - 0.344136 * cbf - 0.714136 * crf), byte(yf + 1.772 * cbf))
    }

    /// Builds a mesh of camera-facing quads (two triangles each) for point-cloud visualization.
    static func meshResource(
        from points: [SIMD3<Float>],
        cameraTransform: simd_float4x4,
        quadHalfMeters: Float
    ) throws -> MeshResource {
        let cap = 12_000
        let pts: [SIMD3<Float>]
        if points.count > cap {
            let step = max(1, points.count / cap)
            var s: [SIMD3<Float>] = []
            s.reserveCapacity(cap)
            var i = 0
            while i < points.count {
                s.append(points[i])
                i += step
            }
            pts = s
        } else {
            pts = points
        }

        guard !pts.isEmpty else {
            throw PointCloudError.empty
        }

        let t = cameraTransform
        let right = simd_normalize(SIMD3<Float>(t.columns.0.x, t.columns.0.y, t.columns.0.z))
        let up = simd_normalize(SIMD3<Float>(t.columns.1.x, t.columns.1.y, t.columns.1.z))
        let h = quadHalfMeters

        var positions: [SIMD3<Float>] = []
        var indices: [UInt32] = []
        positions.reserveCapacity(pts.count * 4)
        indices.reserveCapacity(pts.count * 6)

        var vi: UInt32 = 0
        for p in pts {
            let a = p - right * h - up * h
            let b = p + right * h - up * h
            let c = p + right * h + up * h
            let d = p - right * h + up * h
            positions.append(contentsOf: [a, b, c, d])
            indices.append(contentsOf: [vi, vi &+ 1, vi &+ 2, vi, vi &+ 2, vi &+ 3])
            vi += 4
        }

        var descriptor = MeshDescriptor()
        descriptor.positions = MeshBuffers.Positions(positions)
        descriptor.primitives = .triangles(indices)
        return try MeshResource.generate(from: [descriptor])
    }

    static func pointCloudMaterial() -> RealityKit.Material {
        var mat = UnlitMaterial()
        mat.color = .init(
            tint: UIColor(red: 0.15, green: 0.95, blue: 0.12, alpha: 0.88),
            texture: nil
        )
        if #available(iOS 18.0, *) {
            mat.faceCulling = .none
        }
        return mat
    }

    private enum PointCloudError: Error {
        case empty
    }

    private static func readDepth(
        x: Int, y: Int, base: UnsafeMutableRawPointer, bytesPerRow: Int, format: OSType
    ) -> Float? {
        switch format {
        case kCVPixelFormatType_DepthFloat32:
            let offset = y * bytesPerRow + x * 4
            let v = base.advanced(by: offset).assumingMemoryBound(to: Float32.self).pointee
            return Float(v)
        case kCVPixelFormatType_DepthFloat16:
            let offset = y * bytesPerRow + x * 2
            let bits = base.advanced(by: offset).assumingMemoryBound(to: UInt16.self).pointee
            return Float(Float16(bitPattern: bits))
        default:
            return nil
        }
    }
}
