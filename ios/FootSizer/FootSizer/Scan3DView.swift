import SceneKit
import SwiftUI
import UIKit

/// A SceneKit view the user can orbit, pinch and pan.
struct ScanSceneView: UIViewRepresentable {
    let scene: SCNScene
    let radius: Float

    func makeUIView(context: Context) -> SCNView {
        let view = SCNView()
        view.backgroundColor = .black
        view.antialiasingMode = .multisampling4X
        view.allowsCameraControl = true
        view.defaultCameraController.interactionMode = .orbitTurntable
        view.defaultCameraController.maximumVerticalAngle = 89
        view.defaultCameraController.minimumVerticalAngle = -20
        apply(scene, to: view)
        return view
    }

    func updateUIView(_ view: SCNView, context: Context) {
        if view.scene !== scene { apply(scene, to: view) }
    }

    private func apply(_ scene: SCNScene, to view: SCNView) {
        view.scene = scene
        view.pointOfView = scene.rootNode.childNode(withName: "camera", recursively: false)
        view.defaultCameraController.target = SCNVector3(0, radius * 0.15, 0)
    }
}

/// Loads a recorded scan and rebuilds its 3D models off the main thread.
final class Scan3DLoader: ObservableObject {
    struct Ready {
        /// The foot alone as smooth clay; `nil` when the scan never locked on to a foot.
        let footScene: SCNScene?
        let footRadius: Float
        let footTriangleCount: Int
        let cloudScene: SCNScene
        let meshScene: SCNScene
        let radius: Float
        let pointCount: Int
        let triangleCount: Int
        let texturedShare: Float
        let photoCount: Int
        let hasColor: Bool
        let approximateColor: Bool
    }

    enum State {
        case loading
        case ready(Ready)
        case failed(String)
    }

    @Published private(set) var state: State = .loading
    private var started = false

    func load(_ directory: URL) {
        guard !started else { return }
        started = true
        DispatchQueue.global(qos: .userInitiated).async {
            let result: State
            do {
                let scan = try Scan3D.load(directory)
                if scan.model.cloud.points.isEmpty {
                    result = .failed("This recording has too few points to rebuild in 3D.")
                } else {
                    result = .ready(Ready(
                        footScene: scan.footScene(),
                        footRadius: scan.model.footRadius,
                        footTriangleCount: scan.model.footMesh.triangles.count / 3,
                        cloudScene: scan.cloudScene(),
                        meshScene: scan.meshScene(),
                        radius: scan.model.radius,
                        pointCount: scan.model.cloud.points.count,
                        triangleCount: scan.model.mesh.triangles.count / 3,
                        texturedShare: scan.model.mesh.texturedShare,
                        photoCount: scan.images.count,
                        hasColor: scan.model.hasColor,
                        approximateColor: scan.approximateColor
                    ))
                }
            } catch {
                result = .failed("Couldn't read this recording: \(error.localizedDescription)")
            }
            DispatchQueue.main.async { self.state = result }
        }
    }
}

/// One scan in 3D. The default is the foot alone as a smooth, uncoloured solid; the raw
/// capture (coloured points, textured mesh with its surroundings) is there for checking.
struct Scan3DCompareView: View {
    enum Mode: String, CaseIterable, Identifiable {
        case foot = "Foot"
        case points = "Raw points"
        case mesh = "Raw mesh"
        var id: String { rawValue }
    }

    let directory: URL
    var title: String = "3D scan"
    @StateObject private var loader = Scan3DLoader()
    @State private var mode: Mode = .foot

    var body: some View {
        VStack(spacing: 0) {
            Picker("View", selection: $mode) {
                ForEach(Mode.allCases) { Text($0.rawValue).tag($0) }
            }
            .pickerStyle(.segmented)
            .padding(.horizontal)
            .padding(.vertical, 8)

            switch loader.state {
            case .loading:
                Spacer()
                ProgressView("Rebuilding the scan…")
                Spacer()
            case .failed(let message):
                Spacer()
                Text(message)
                    .multilineTextAlignment(.center)
                    .foregroundStyle(.secondary)
                    .padding()
                Spacer()
            case .ready(let ready):
                switch mode {
                case .foot:
                    if let scene = ready.footScene {
                        pane("Foot", detail: "\(ready.footTriangleCount.formatted()) triangles",
                             scene: scene, radius: ready.footRadius)
                    } else {
                        Spacer()
                        Text("This scan didn't lock on to a foot, so there is no foot model. The raw views show what was captured.")
                            .multilineTextAlignment(.center)
                            .foregroundStyle(.secondary)
                            .padding()
                        Spacer()
                    }
                case .points:
                    pane("Point cloud", detail: "\(ready.pointCount.formatted()) points",
                         scene: ready.cloudScene, radius: ready.radius)
                case .mesh:
                    pane("Textured mesh", detail: meshDetail(ready), scene: ready.meshScene, radius: ready.radius)
                }
                if mode == .foot, ready.footScene != nil {
                    Text("Built from the depth scan alone. The sole and the top of the ankle are closed off flat, and parts the camera never saw are filled in.")
                        .font(.caption)
                        .foregroundStyle(.secondary)
                        .frame(maxWidth: .infinity, alignment: .leading)
                        .padding(.horizontal)
                        .padding(.vertical, 8)
                } else if mode != .foot, let note = note(ready) {
                    Text(note)
                        .font(.caption)
                        .foregroundStyle(.secondary)
                        .frame(maxWidth: .infinity, alignment: .leading)
                        .padding(.horizontal)
                        .padding(.vertical, 8)
                }
            }
        }
        .navigationTitle(title)
        .navigationBarTitleDisplayMode(.inline)
        .onAppear { loader.load(directory) }
    }

    private func pane(_ name: String, detail: String, scene: SCNScene, radius: Float) -> some View {
        ScanSceneView(scene: scene, radius: radius)
            .overlay(alignment: .topLeading) {
                VStack(alignment: .leading, spacing: 2) {
                    Text(name).font(.subheadline.weight(.semibold))
                    Text(detail).font(.caption)
                }
                .foregroundStyle(.white)
                .padding(.horizontal, 10)
                .padding(.vertical, 6)
                .background(.black.opacity(0.45), in: RoundedRectangle(cornerRadius: 8))
                .padding(10)
                .allowsHitTesting(false)
            }
            .padding(.bottom, 2)
    }

    private func meshDetail(_ ready: Scan3DLoader.Ready) -> String {
        var text = "\(ready.triangleCount.formatted()) triangles"
        if ready.photoCount > 0 {
            let photos = ready.photoCount == 1 ? "1 photo" : "\(ready.photoCount) photos"
            text += " · \(Int((ready.texturedShare * 100).rounded()))% painted from \(photos)"
        }
        return text
    }

    private func note(_ ready: Scan3DLoader.Ready) -> String? {
        if ready.approximateColor {
            return "Recorded before colour capture: colour comes from the one photo saved at the end of the scan, so only the side it shows is painted. New scans are coloured all round."
        }
        if !ready.hasColor && ready.photoCount == 0 {
            return "This recording has no colour, so height is shown instead."
        }
        return nil
    }
}

/// Every recorded scan, newest first; tap one to see it in 3D.
struct RecordedScansView: View {
    struct Row: Identifiable {
        let directory: URL
        let title: String
        let subtitle: String
        var id: String { directory.lastPathComponent }
    }

    @State private var rows: [Row] = []

    var body: some View {
        List(rows) { row in
            NavigationLink {
                Scan3DCompareView(directory: row.directory, title: row.title)
            } label: {
                VStack(alignment: .leading, spacing: 3) {
                    Text(row.title)
                    Text(row.subtitle)
                        .font(.caption)
                        .foregroundStyle(.secondary)
                }
            }
        }
        .overlay {
            if rows.isEmpty {
                Text("No recorded scans yet. Scan a foot and it will appear here.")
                    .multilineTextAlignment(.center)
                    .foregroundStyle(.secondary)
                    .padding()
            }
        }
        .navigationTitle("Scans in 3D")
        .navigationBarTitleDisplayMode(.inline)
        .onAppear { rows = Self.loadRows() }
    }

    static func loadRows() -> [Row] {
        ScanRecorder.bundleDirectories().reversed().compactMap { dir in
            guard let meta = ScanRecorder.loadMeta(dir) else { return nil }
            return Row(directory: dir, title: title(for: meta), subtitle: subtitle(for: meta))
        }
    }

    static func title(for meta: ScanBundleMeta) -> String {
        let foot: String
        switch meta.side {
        case "left": foot = "Left foot"
        case "right": foot = "Right foot"
        default: foot = "Foot"
        }
        return meta.outcome == "measured" ? foot : "\(foot) (not measured)"
    }

    static func subtitle(for meta: ScanBundleMeta) -> String {
        var parts: [String] = []
        if let date = ISO8601DateFormatter().date(from: meta.createdAt) {
            parts.append(date.formatted(date: .abbreviated, time: .shortened))
        }
        parts.append("\(meta.pointCount.formatted()) samples")
        let photos = meta.keyframes?.count ?? 0
        if meta.hasColors == true {
            parts.append(photos > 0 ? "colour, \(photos) photos" : "colour")
        }
        return parts.joined(separator: " · ")
    }
}
