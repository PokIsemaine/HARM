use std::io::Write;
use std::path::Path;

fn main() -> Result<(), String> {
    let out = std::path::PathBuf::from(std::env::var("OUT_DIR").unwrap());

    // for use in docker build where file changes can be wonky
    println!("cargo:rerun-if-env-changed=FORCE_REBUILD");

    let version = rustc_version::version().unwrap();
    println!("cargo:rustc-env=RUSTC_VERSION={version}");

    // Compile submit_context.proto first
    if Path::new("proto/submit_context.proto").exists() {
        println!("cargo:rerun-if-changed=proto/submit_context.proto");
        tonic_build::configure()
            .protoc_arg("--experimental_allow_proto3_optional")
            .compile_protos(&["proto/submit_context.proto"], &["proto"])
            .map_err(|e| format!("protobuf compilation failed: {e}"))?;

        let generated_source_path = out.join("submit_context.rs");
        let code = std::fs::read_to_string(generated_source_path).unwrap();
        let mut file = std::fs::OpenOptions::new()
            .write(true)
            .truncate(true)
            .create(true)
            .open("src/serde/generated/submit_context.rs")
            .unwrap();
        file.write_all(code.as_str().as_ref()).unwrap();
    }

    // Compile ballista.proto
    if Path::new("proto/ballista.proto").exists() {
        println!("cargo:rerun-if-changed=proto/ballista.proto");
        tonic_build::configure()
            .extern_path(".submit_context", "submit_context")
            .extern_path(".datafusion_common", "::datafusion_proto_common")
            .extern_path(".datafusion", "::datafusion_proto::protobuf")
            .protoc_arg("--experimental_allow_proto3_optional")
            .compile_protos(&["proto/ballista.proto"], &["proto"])
            .map_err(|e| format!("protobuf compilation failed: {e}"))?;

        let generated_source_path = out.join("ballista.protobuf.rs");
        let code = format!(
            "use crate::serde::generated::submit_context;\n{}",
            std::fs::read_to_string(generated_source_path).unwrap()
        );
        let mut file = std::fs::OpenOptions::new()
            .write(true)
            .truncate(true)
            .create(true)
            .open("src/serde/generated/ballista.rs")
            .unwrap();
        file.write_all(code.as_str().as_ref()).unwrap();
    }

    // Compile brain_server.proto
    if Path::new("proto/brain_server.proto").exists() {
        println!("cargo:rerun-if-changed=proto/brain_server.proto");
        tonic_build::configure()
            .extern_path(".submit_context", "submit_context")
            .extern_path(".datafusion_common", "::datafusion_proto_common")
            .extern_path(".datafusion", "::datafusion_proto::protobuf")
            .protoc_arg("--experimental_allow_proto3_optional")
            .compile_protos(&["proto/brain_server.proto"], &["proto"])
            .map_err(|e| format!("protobuf compilation failed: {e}"))?;

        let generated_source_path = out.join("brain_server.protobuf.rs");
        let code = format!(
            "use crate::serde::generated::submit_context;\n{}",
            std::fs::read_to_string(generated_source_path).unwrap()
        );

        let mut file = std::fs::OpenOptions::new()
            .write(true)
            .truncate(true)
            .create(true)
            .open("src/serde/generated/brain_server.rs")
            .unwrap();
        file.write_all(code.as_str().as_ref()).unwrap();
    }

    Ok(())
}
