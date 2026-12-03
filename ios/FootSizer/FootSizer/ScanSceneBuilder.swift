import CoreGraphics
import CoreImage
import Foundation
import ImageIO
import SceneKit
import simd

/// SceneKit content for the two 3D views of a scan. No UIKit, so the same code renders
/// offline on macOS when replaying recorded bundles.
enum ScanSceneBuilder {

    // MARK: - Point cloud

    static func cloudNode(_ cloud: ScanReconstruction.Cloud, pointSizeM: Float = 0.0028) -> SCNNode {
        let node = SCNNode()
        guard !cloud.points.isEmpty else { return node }
        let colors: [SIMD3<Float>] = cloud.colors.count == cloud.points.count
            ? cloud.colors
            : cloud.points.map { heightColor($0.y) }

        let element = SCNGeometryElement(
            data: indexData(Array(0..<UInt32(cloud.points.count))),
            primitiveType: .point, primitiveCount: cloud.points.count,
            bytesPerIndex: MemoryLayout<UInt32>.size
        )
        element.pointSize = CGFloat(pointSizeM)
        element.minimumPointScreenSpaceRadius = 1.2
        element.maximumPointScreenSpaceRadius = 14

        let geometry = SCNGeometry(sources: [vec3Source(cloud.points, .vertex), colorSource(colors)], elements: [element])
        let material = SCNMaterial()
        material.lightingModel = .constant
        material.diffuse.contents = white
        material.isDoubleSided = true
        geometry.materials = [material]
        node.geometry = geometry
        return node
    }

    // MARK: - Mesh

    /// `images` are the keyframe photos by keyframe index. Triangles without a photo fall
    /// back to vertex colours, and a scan without any colour is drawn as lit clay.
    static func meshNode(_ mesh: ScanReconstruction.Mesh, images: [Int: CGImage]) -> SCNNode {
        let node = SCNNode()
        guard !mesh.positions.isEmpty else { return node }

        var plain = mesh.plainTriangles
        for patch in mesh.patches {
            guard let image = images[patch.keyframe] else {
                // Photo missing: these triangles cannot be textured after all.
                plain.append(contentsOf: remap(patch, onto: mesh))
                continue
            }
            let uvData = patch.uvs.withUnsafeBufferPointer { Data(buffer: $0) }
            let uvSource = SCNGeometrySource(
                data: uvData, semantic: .texcoord, vectorCount: patch.uvs.count,
                usesFloatComponents: true, componentsPerVector: 2,
                bytesPerComponent: MemoryLayout<Float>.size, dataOffset: 0,
                dataStride: MemoryLayout<SIMD2<Float>>.stride
            )
            let geometry = SCNGeometry(
                sources: [vec3Source(patch.positions, .vertex), vec3Source(patch.normals, .normal), uvSource],
                elements: [triangleElement(patch.triangles)]
            )
            let material = SCNMaterial()
            // The photo already holds the room's lighting, so show it as is.
            material.lightingModel = .constant
            material.diffuse.contents = image
            material.diffuse.wrapS = .clamp
            material.diffuse.wrapT = .clamp
            material.diffuse.mipFilter = .linear
            material.isDoubleSided = true
            geometry.materials = [material]
            node.addChildNode(SCNNode(geometry: geometry))
        }

        if !plain.isEmpty {
            var sources = [vec3Source(mesh.positions, .vertex), vec3Source(mesh.normals, .normal)]
            let material = SCNMaterial()
            material.isDoubleSided = true
            if mesh.colors.count == mesh.positions.count {
                sources.append(colorSource(mesh.colors))
                material.lightingModel = .constant
                material.diffuse.contents = white
            } else {
                material.lightingModel = .blinn
                material.diffuse.contents = CGColor(srgbRed: 0.78, green: 0.74, blue: 0.70, alpha: 1)
                material.specular.contents = CGColor(srgbRed: 0.15, green: 0.15, blue: 0.15, alpha: 1)
            }
            let geometry = SCNGeometry(sources: sources, elements: [triangleElement(plain)])
            geometry.materials = [material]
            node.addChildNode(SCNNode(geometry: geometry))
        }
        return node
    }

    // MARK: - Scene

    /// A scene holding `content`, lit, with a camera looking down at it from the front-side.
    static func scene(with content: SCNNode, radius: Float) -> SCNScene {
        let scene = SCNScene()
        scene.background.contents = CGColor(srgbRed: 0.06, green: 0.065, blue: 0.075, alpha: 1)
        scene.rootNode.addChildNode(content)

        let r = max(0.05, radius)
        let camera = SCNCamera()
        camera.fieldOfView = 38
        camera.zNear = 0.01
        camera.zFar = Double(r) * 40
        let cameraNode = SCNNode()
        cameraNode.name = "camera"
        cameraNode.camera = camera
        cameraNode.simdPosition = simd_normalize(SIMD3<Float>(0.55, 0.75, 0.85)) * (r * 2.9)
        cameraNode.simdLook(at: SIMD3<Float>(0, r * 0.15, 0))
        scene.rootNode.addChildNode(cameraNode)

        let ambient = SCNLight()
        ambient.type = .ambient
        ambient.intensity = 450
        let ambientNode = SCNNode()
        ambientNode.light = ambient
        scene.rootNode.addChildNode(ambientNode)
        for (direction, intensity) in [(SIMD3<Float>(0.5, 1.0, 0.7), CGFloat(750)), (SIMD3<Float>(-0.8, 0.5, -0.6), CGFloat(350))] {
            let light = SCNLight()
            light.type = .directional
            light.intensity = intensity
            let lightNode = SCNNode()
            lightNode.light = light
            lightNode.simdPosition = direction
            lightNode.simdLook(at: .zero)
            scene.rootNode.addChildNode(lightNode)
        }
        return scene
    }

    // MARK: - Helpers

    private static let white = CGColor(srgbRed: 1, green: 1, blue: 1, alpha: 1)

    /// Blue-green near the floor rising to warm yellow: stands in for colour on scans
    /// recorded before colour was captured.
    static func heightColor(_ y: Float) -> SIMD3<Float> {
        let t = min(1, max(0, y / 0.12))
        let low = SIMD3<Float>(0.16, 0.42, 0.62), mid = SIMD3<Float>(0.30, 0.74, 0.58), high = SIMD3<Float>(0.98, 0.84, 0.40)
        return t < 0.5 ? low + (mid - low) * (t * 2) : mid + (high - mid) * ((t - 0.5) * 2)
    }

    private static func srgbToLinear(_ c: Float) -> Float {
        c <= 0.04045 ? c / 12.92 : pow((c + 0.055) / 1.055, 2.4)
    }

    private static func vec3Source(_ v: [SIMD3<Float>], _ semantic: SCNGeometrySource.Semantic) -> SCNGeometrySource {
        // SIMD3<Float> is padded to 16 bytes; say so with the stride.
        let data = v.withUnsafeBufferPointer { Data(buffer: $0) }
        return SCNGeometrySource(
            data: data, semantic: semantic, vectorCount: v.count,
            usesFloatComponents: true, componentsPerVector: 3,
            bytesPerComponent: MemoryLayout<Float>.size, dataOffset: 0,
            dataStride: MemoryLayout<SIMD3<Float>>.stride
        )
    }

    /// Vertex colours are read as linear light, so sRGB values are converted first.
    private static func colorSource(_ srgb: [SIMD3<Float>]) -> SCNGeometrySource {
        var rgba = [SIMD4<Float>]()
        rgba.reserveCapacity(srgb.count)
        for c in srgb {
            rgba.append(SIMD4<Float>(srgbToLinear(c.x), srgbToLinear(c.y), srgbToLinear(c.z), 1))
        }
        let data = rgba.withUnsafeBufferPointer { Data(buffer: $0) }
        return SCNGeometrySource(
            data: data, semantic: .color, vectorCount: rgba.count,
            usesFloatComponents: true, componentsPerVector: 4,
            bytesPerComponent: MemoryLayout<Float>.size, dataOffset: 0,
            dataStride: MemoryLayout<SIMD4<Float>>.stride
        )
    }

    private static func indexData(_ indices: [UInt32]) -> Data {
        indices.withUnsafeBufferPointer { Data(buffer: $0) }
    }

    private static func triangleElement(_ indices: [UInt32]) -> SCNGeometryElement {
        SCNGeometryElement(
            data: indexData(indices), primitiveType: .triangles,
            primitiveCount: indices.count / 3, bytesPerIndex: MemoryLayout<UInt32>.size
        )
    }

    /// A patch's triangles as indices into the whole mesh (matched by position).
    private static func remap(_ patch: ScanReconstruction.Patch, onto mesh: ScanReconstruction.Mesh) -> [UInt32] {
        var lookup: [SIMD3<Float>: UInt32] = [:]
        lookup.reserveCapacity(mesh.positions.count)
        for (i, p) in mesh.positions.enumerated() { lookup[p] = UInt32(i) }
        var out: [UInt32] = []
        var t = 0
        while t + 2 < patch.triangles.count {
            let ids = (0..<3).compactMap { lookup[patch.positions[Int(patch.triangles[t + $0])]] }
            if ids.count == 3 { out.append(contentsOf: ids) }
            t += 3
        }
        return out
    }
}

/// A recorded scan turned into its two 3D models, with the photos the mesh is painted from.
struct Scan3D {
    var model: ScanReconstruction.Model
    /// Keyframe photos by keyframe index.
    var images: [Int: CGImage]
    /// Colour comes from the single end-of-scan photo of a recording made before colour was
    /// captured: one viewpoint, assumed lens, so it is approximate and covers one side only.
    var approximateColor = false

    /// Horizontal focal length ÷ image width assumed for the wide camera when a recording
    /// does not say (ARKit reports about this for recent iPhones).
    static let assumedFocal: Float = 0.72

    static func load(_ directory: URL, options: ScanReconstruction.Options = .init()) throws -> Scan3D {
        let scan = try ScanRecorder.load(directory)
        var input = ScanReconstruction.Input(scan: scan)
        var images: [Int: CGImage] = [:]
        var approximate = false

        // `Input(scan:)` keeps the well-formed keyframes in order; number the photos the same way.
        let usable = (scan.meta.keyframes ?? []).filter { $0.cameraTransform.count == 16 && $0.intrinsics.count == 4 }
        for (i, k) in usable.enumerated() {
            if let image = cgImage(at: scan.keyframeURL(k)) { images[i] = image }
        }

        if usable.isEmpty, scan.colors.isEmpty, scan.meta.capturePath == "lidar",
           let last = scan.meta.frames.last, let m = last.cameraTransform, m.count == 16,
           let photo = sensorOrientedPhoto(at: directory.appendingPathComponent("photo.jpg")) {
            // Older recording: the only picture is the portrait photo of the final frame.
            let aspect = Float(photo.width) / Float(max(1, photo.height))
            input.keyframes = [ScanReconstruction.Keyframe(
                cameraTransform: simd_float4x4(
                    SIMD4<Float>(m[0], m[1], m[2], m[3]), SIMD4<Float>(m[4], m[5], m[6], m[7]),
                    SIMD4<Float>(m[8], m[9], m[10], m[11]), SIMD4<Float>(m[12], m[13], m[14], m[15])
                ),
                intrinsics: SIMD4<Float>(assumedFocal, assumedFocal * aspect, 0.5, 0.5),
                frameIndex: last.index
            )]
            images[0] = photo
            approximate = true
        }

        var model = ScanReconstruction.build(input, options: options)
        if approximate, let photo = images[0], let pixels = PixelGrid(photo) {
            ScanReconstruction.colorize(&model.cloud, keyframes: model.keyframes) { _, uv in pixels.srgb(at: uv) }
        }
        return Scan3D(model: model, images: images, approximateColor: approximate)
    }

    func cloudScene() -> SCNScene {
        ScanSceneBuilder.scene(with: ScanSceneBuilder.cloudNode(model.cloud), radius: model.radius)
    }

    /// The foot on its own as smooth clay, or `nil` when the scan has no locked-on foot.
    func footScene() -> SCNScene? {
        guard !model.footMesh.triangles.isEmpty else { return nil }
        return ScanSceneBuilder.scene(with: ScanSceneBuilder.meshNode(model.footMesh, images: [:]), radius: model.footRadius)
    }

    func meshScene() -> SCNScene {
        ScanSceneBuilder.scene(with: ScanSceneBuilder.meshNode(model.mesh, images: images), radius: model.radius)
    }

    private static func cgImage(at url: URL) -> CGImage? {
        guard let source = CGImageSourceCreateWithURL(url as CFURL, nil) else { return nil }
        return CGImageSourceCreateImageAtIndex(source, 0, nil)
    }

    /// `photo.jpg` is saved turned upright for portrait; turn it back to how the sensor saw it.
    private static func sensorOrientedPhoto(at url: URL) -> CGImage? {
        guard let image = CIImage(contentsOf: url) else { return nil }
        let turned = image.oriented(.left)
        return CIContext().createCGImage(turned, from: turned.extent)
    }
}

/// Random access to an image's pixels.
struct PixelGrid {
    let width: Int, height: Int
    private let bytes: [UInt8]

    init?(_ image: CGImage) {
        let w = image.width, h = image.height
        guard w > 0, h > 0, let space = CGColorSpace(name: CGColorSpace.sRGB) else { return nil }
        var data = [UInt8](repeating: 0, count: w * h * 4)
        let drawn: Bool = data.withUnsafeMutableBytes { buf in
            guard let ctx = CGContext(
                data: buf.baseAddress, width: w, height: h, bitsPerComponent: 8, bytesPerRow: w * 4,
                space: space, bitmapInfo: CGImageAlphaInfo.noneSkipLast.rawValue
            ) else { return false }
            ctx.draw(image, in: CGRect(x: 0, y: 0, width: w, height: h))
            return true
        }
        guard drawn else { return nil }
        width = w; height = h; bytes = data
    }

    /// sRGB 0…1 at normalised coordinates, (0, 0) top-left.
    func srgb(at uv: SIMD2<Float>) -> SIMD3<Float>? {
        guard uv.x >= 0, uv.x <= 1, uv.y >= 0, uv.y <= 1 else { return nil }
        let x = min(width - 1, Int(uv.x * Float(width))), y = min(height - 1, Int(uv.y * Float(height)))
        let o = (y * width + x) * 4
        return SIMD3<Float>(Float(bytes[o]), Float(bytes[o + 1]), Float(bytes[o + 2])) / 255
    }
}
