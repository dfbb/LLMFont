fn main() {
    println!("cargo:rerun-if-env-changed=MLX_C_LIB_DIR");
    println!("cargo:rerun-if-env-changed=MLX_LIB_DIR");

    let target_os = std::env::var("CARGO_CFG_TARGET_OS").unwrap_or_default();
    let target_arch = std::env::var("CARGO_CFG_TARGET_ARCH").unwrap_or_default();
    if target_os != "macos" || target_arch != "aarch64" {
        return;
    }

    let mut search_dirs = Vec::new();
    if let Ok(dir) = std::env::var("MLX_C_LIB_DIR") {
        if !dir.is_empty() {
            search_dirs.push(dir);
        }
    }
    search_dirs.push("/opt/homebrew/opt/mlx-c/lib".to_string());

    if let Ok(dir) = std::env::var("MLX_LIB_DIR") {
        if !dir.is_empty() {
            search_dirs.push(dir);
        }
    }
    search_dirs.push("/opt/homebrew/opt/mlx/lib".to_string());

    for dir in search_dirs {
        println!("cargo:rustc-link-search=native={dir}");
        println!("cargo:rustc-link-arg=-Wl,-rpath,{dir}");
    }
    println!("cargo:rustc-link-lib=dylib=mlxc");
}
