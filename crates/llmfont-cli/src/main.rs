use clap::Parser;
use llmfont_cli::{run_cli, Cli};

fn main() -> std::process::ExitCode {
    let cli = Cli::parse();
    match run_cli(cli) {
        Ok(code) => code.as_process_exit(),
        Err(err) => {
            eprintln!("error: {err}");
            err.exit_code().as_process_exit()
        }
    }
}
