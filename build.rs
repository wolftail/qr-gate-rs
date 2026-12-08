use std::env;
use std::path::PathBuf;

fn main() {
    println!("cargo:rerun-if-env-changed=NCNN_DIR");
    println!("cargo:rerun-if-env-changed=NCNN_LIB_DIR");
    println!("cargo:rerun-if-env-changed=NCNN_INCLUDE_DIR");

    if env::var_os("CARGO_FEATURE_NCNN").is_none() {
        return;
    }

    if env::var_os("NCNN_INCLUDE_DIR").is_none() {
        panic!(
            "set NCNN_INCLUDE_DIR to the directory containing c_api.h (run scripts/build_ncnn.sh)"
        );
    }

    let lib_dir = if let Ok(dir) = env::var("NCNN_LIB_DIR") {
        PathBuf::from(dir)
    } else {
        let root = env::var("NCNN_DIR").expect(
            "enable feature `ncnn` only after setting NCNN_DIR (or NCNN_LIB_DIR/NCNN_INCLUDE_DIR)",
        );
        PathBuf::from(root).join("lib")
    };
    assert!(
        lib_dir.join("libncnn.a").is_file() || lib_dir.join("ncnn.lib").is_file(),
        "libncnn static library not found in {} (run scripts/build_ncnn.sh)",
        lib_dir.display()
    );

    println!("cargo:rustc-link-search=native={}", lib_dir.display());
    println!("cargo:rustc-link-lib=static=ncnn");

    #[cfg(target_os = "macos")]
    println!("cargo:rustc-link-lib=dylib=c++");

    #[cfg(not(target_os = "macos"))]
    {
        println!("cargo:rustc-link-lib=dylib=stdc++");
        println!("cargo:rustc-link-lib=dylib=pthread");
        println!("cargo:rustc-link-lib=dylib=dl");
        println!("cargo:rustc-link-lib=dylib=m");
        println!("cargo:rustc-link-lib=dylib=z");
    }
}
