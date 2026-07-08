// Image Creator Studio デスクトップシェル本体。
//
// 役割:
//   - 起動時に Python backend(FastAPI/ComfyUIオーケストレーション層)を子プロセスとして起動する
//   - アプリ終了時にその子プロセスを確実に停止する
//   - フロントエンドへ backend のベースURLを提供する
// フロントは backend の HTTP API を直接 fetch する設計のため、Rust 側は最小限に保つ。

use std::ffi::OsStr;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Mutex;

#[cfg(windows)]
use std::os::windows::process::CommandExt;
#[cfg(windows)]
use std::os::windows::io::AsRawHandle;

#[cfg(windows)]
use windows::Win32::Foundation::{CloseHandle, HANDLE};
#[cfg(windows)]
use windows::Win32::System::JobObjects::{
    AssignProcessToJobObject, CreateJobObjectW, JobObjectExtendedLimitInformation,
    SetInformationJobObject, JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE,
    JOBOBJECT_EXTENDED_LIMIT_INFORMATION,
};

use tauri::{AppHandle, Emitter, Manager, RunEvent, State};

/// backend のデフォルトポート(backend 側 config の既定値と一致させる)。
const BACKEND_PORT: u16 = 8787;

/// Windows でコンソールウィンドウを表示せずに子プロセスを起動するフラグ(CREATE_NO_WINDOW)。
#[cfg(windows)]
const CREATE_NO_WINDOW: u32 = 0x0800_0000;

/// backend が起動直後(ポート8787のbind失敗等)に異常終了した場合の再起動の最大回数。
/// アプリ再起動時に直前セッションの backend が 8787 を保持したままだと、新 backend が
/// [WinError 10048] で即終了する。ポート解放を待って再起動し、フロントを固着させず自己復帰させる。
const MAX_BACKEND_RELAUNCHES: u32 = 20;
/// 起動監視の猶予秒。spawn 後この秒数だけ生存を確認できれば bind 成功=起動継続とみなす。
/// bind失敗は通常1〜2秒で終了するため、取りこぼさない十分な長さにする。
const STARTUP_GRACE_SECS: u64 = 8;

/// 起動した backend 子プロセスを保持する共有状態。
struct BackendProcess(Mutex<Option<Child>>);

/// アプリ終了処理中フラグ。ExitRequested で true にし、起動監視スレッドが終了処理中に backend を
/// 再起動しないようにする(意図的な kill を「異常終了」と誤認して再spawnするのを防ぐ)。
struct ShuttingDown(AtomicBool);

/// backend(とそれが起動する ComfyUI)を desktop.exe の寿命に縛り付ける Job Object のハンドル。
///
/// この HANDLE が閉じられる(=desktop.exe の終了。正常終了・クラッシュ・タスク強制終了の
/// いずれでも OS が当該プロセスの全ハンドルを閉じる)と、KILL_ON_JOB_CLOSE により Job 内の
/// 全プロセスが OS によって確実に終了する。孤児化した backend/ComfyUI が data_dir をロックし、
/// アンインストール時に削除し残す事象を防ぐ。アプリの寿命中はこのハンドルを保持して開いたままにする。
// フィールドは「Job ハンドルを開いたまま保持して寿命を延ばす」目的で持つだけで読み出さない。
#[cfg(windows)]
#[allow(dead_code)]
struct BackendJob(HANDLE);

// HANDLE は生ポインタを含むため自動では Send/Sync にならないが、ここでは開いたままの
// ハンドルを保持して寿命を延ばす目的にのみ使い、参照外しは行わないため安全に共有できる。
#[cfg(windows)]
unsafe impl Send for BackendJob {}
#[cfg(windows)]
unsafe impl Sync for BackendJob {}

/// KILL_ON_JOB_CLOSE 設定の空の Job Object を作成して保持用ハンドルを返す。
/// 失敗時は None(機能を諦め、従来どおり ExitRequested 時の停止に委ねる)。
/// backend の再起動でも同一 Job に子を追加割り当てできるよう、子の割り当ては別関数に分ける
/// (アプリ寿命中このハンドルを開いたまま保持し、desktop.exe 終了で Job 内の全プロセスを終了させる)。
#[cfg(windows)]
fn create_kill_on_close_job() -> Option<BackendJob> {
    unsafe {
        let job = CreateJobObjectW(None, windows::core::PCWSTR::null()).ok()?;
        let mut info = JOBOBJECT_EXTENDED_LIMIT_INFORMATION::default();
        info.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE;
        let set = SetInformationJobObject(
            job,
            JobObjectExtendedLimitInformation,
            &info as *const _ as *const core::ffi::c_void,
            std::mem::size_of::<JOBOBJECT_EXTENDED_LIMIT_INFORMATION>() as u32,
        );
        if set.is_err() {
            let _ = CloseHandle(job);
            return None;
        }
        Some(BackendJob(job))
    }
}

/// 子プロセスを既存の Job Object に割り当てる(best-effort。失敗しても致命ではない=ExitRequested の
/// taskkill が別途 backend を停止する)。再起動のたびに新しい子を同一 Job に追加する。
#[cfg(windows)]
fn assign_child_to_job(job: HANDLE, child: &Child) {
    unsafe {
        if AssignProcessToJobObject(job, HANDLE(child.as_raw_handle())).is_err() {
            eprintln!("警告: backend を Job に割り当てできませんでした");
        }
    }
}

/// フロントへ backend のベースURLを返すコマンド。
#[tauri::command]
fn backend_url() -> String {
    format!("http://127.0.0.1:{BACKEND_PORT}")
}

/// フロントへ通知する backend の準備状態。
/// phase: "building-venv" | "installing-backend" | "updating-backend" | "starting" | "error"。
#[derive(Clone, serde::Serialize)]
struct BackendStatus {
    phase: String,
    message: String,
}

/// 直近に emit した BackendStatus の保持。emit はフロントのリスナー登録前に発火しうる
/// (特に更新時の updating-backend は起動直後 ~200ms で1回だけ発火する)ため、フロントは起動時に
/// backend_status コマンドで最新状態を取得して取りこぼしを補完する。
struct LastStatus(Mutex<Option<BackendStatus>>);

/// フロントへ直近の backend 準備状態を返すコマンド(イベント取りこぼし時の補完用)。
#[tauri::command]
fn backend_status(state: State<'_, LastStatus>) -> Option<BackendStatus> {
    state.0.lock().ok().and_then(|guard| guard.clone())
}

/// backend 準備状態を全ウィンドウのフロントへ通知する。
/// リスナー登録前に送ると取りこぼされるため、直近状態を LastStatus にも保持し、フロントは
/// 起動時の backend_status コマンド+経過時間でのセットアップ表示切替で補完する。
fn emit_status(app: &AppHandle, phase: &str, message: &str) {
    let status = BackendStatus {
        phase: phase.to_string(),
        message: message.to_string(),
    };
    if let Some(state) = app.try_state::<LastStatus>() {
        if let Ok(mut guard) = state.0.lock() {
            *guard = Some(status.clone());
        }
    }
    let _ = app.emit("backend-status", status);
}

/// data_dir(= %LOCALAPPDATA%\ImageCreatorStudio)を返す。backend config.py の既定と一致させる。
fn data_root() -> Option<PathBuf> {
    std::env::var_os("LOCALAPPDATA").map(|p| PathBuf::from(p).join("ImageCreatorStudio"))
}

/// 同梱した起動ブートストラップ資材(uv.exe と ics_backend wheel)を探索する。
/// バンドルのリソース配置差異に強くするため複数候補を探索し、見つからなければ None を返す
/// (=開発ビルド等で同梱物が無い場合。呼び出し側は dev venv 等へフォールバックする)。
fn locate_bundled_bootstrap(app: &AppHandle) -> Option<(PathBuf, PathBuf)> {
    let resource_dir = app.path().resource_dir().ok()?;
    let candidates = [
        resource_dir.join("resources").join("backend-bootstrap"),
        resource_dir.join("backend-bootstrap"),
        resource_dir,
    ];
    for dir in candidates {
        let uv = dir.join("uv.exe");
        if uv.exists() {
            if let Some(wheel) = find_wheel(&dir) {
                return Some((uv, wheel));
            }
        }
    }
    None
}

/// 指定ディレクトリ直下の最初の .whl を返す。
fn find_wheel(dir: &Path) -> Option<PathBuf> {
    for entry in std::fs::read_dir(dir).ok()?.flatten() {
        let path = entry.path();
        if path.extension().and_then(|e| e.to_str()) == Some("whl") {
            return Some(path);
        }
    }
    None
}

/// uv を data_dir 隔離環境で実行し、成功可否を返す。
/// uv のキャッシュ・取得Python を data_dir 配下へ向け、完全アンインストールを維持する。
/// uv の出力は失敗診断用に log_path へ追記する(クリーン機での構築失敗の原因究明のため)。
fn run_uv(uv: &Path, args: &[&OsStr], cache_dir: &Path, python_dir: &Path, log_path: &Path) -> bool {
    let mut command = Command::new(uv);
    command
        .args(args)
        .env("UV_CACHE_DIR", cache_dir)
        .env("UV_PYTHON_INSTALL_DIR", python_dir);
    // uv の stdout/stderr をログへ追記(コンソール窓は出さない)。開けなければ破棄する。
    match std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(log_path)
    {
        Ok(file) => {
            let err = file
                .try_clone()
                .map(Stdio::from)
                .unwrap_or_else(|_| Stdio::null());
            command.stdout(Stdio::from(file)).stderr(err);
        }
        Err(_) => {
            command.stdout(Stdio::null()).stderr(Stdio::null());
        }
    }
    #[cfg(windows)]
    command.creation_flags(CREATE_NO_WINDOW);

    let mut child = match command.spawn() {
        Ok(child) => child,
        Err(err) => {
            eprintln!("uv の起動に失敗しました: {err}");
            return false;
        }
    };
    // セットアップ中の uv も desktop.exe の終了で確実に道連れにする(孤児化して runtime/uv.exe や
    // 構築中 venv をロックし、アンインストール残置・再起動時の venv 競合になるのを防ぐ)。Job は
    // 待機中のみ保持し、uv 終了後にハンドルを閉じる。
    #[cfg(windows)]
    let job = {
        let created = create_kill_on_close_job();
        if let Some(ref j) = created {
            assign_child_to_job(j.0, &child);
        }
        created
    };
    let ok = matches!(child.wait(), Ok(status) if status.success());
    #[cfg(windows)]
    if let Some(job) = job {
        unsafe {
            let _ = CloseHandle(job.0);
        }
    }
    ok
}

/// backend-venv が「利用可能」か判定する。python.exe だけでなく ics_backend パッケージの
/// 存在も確認し、pip install 途中で中断された中途半端な venv を「構築済み」と誤認しない。
/// (誤認すると起動のたびに ModuleNotFoundError で失敗し、再構築もされず永久に壊れるため。)
fn is_backend_venv_ready(venv_dir: &Path) -> bool {
    venv_dir.join("Scripts").join("python.exe").exists()
        && venv_dir
            .join("Lib")
            .join("site-packages")
            .join("ics_backend")
            .join("__init__.py")
            .exists()
}

/// backend の Python 環境の準備結果。
enum PythonPrep {
    /// 使用可能な python.exe。
    Ready(PathBuf),
    /// 準備に失敗した(ユーザーへ通知すべきメッセージ付き)。
    Failed(String),
    /// 同梱物が無く構築に至らない(開発ビルド等。通知不要)。
    Unavailable,
}

/// 同梱の uv と wheel を用いて data_dir 配下に backend-venv を構築する(クリーンWindowsの初回起動)。
/// 構築物(venv・uvキャッシュ・取得Python)はすべて data_dir 配下に閉じ込め、アンインストール時に
/// 一括削除できるようにする。オンライン(PyPI)から依存を取得するため初回のみ数分かかる。
fn build_backend_venv(app: &AppHandle) -> PythonPrep {
    let Some(data_dir) = data_root() else {
        return PythonPrep::Failed(
            "データフォルダの場所を特定できませんでした(LOCALAPPDATA未設定)。".to_string(),
        );
    };
    let runtime = data_dir.join("runtime");
    let venv = runtime.join("backend-venv");
    let venv_python = venv.join("Scripts").join("python.exe");

    // 同梱物が無ければ構築しない(開発ビルド等)。
    let Some((bundled_uv, wheel)) = locate_bundled_bootstrap(app) else {
        return PythonPrep::Unavailable;
    };

    if std::fs::create_dir_all(&runtime).is_err() {
        return PythonPrep::Failed("実行環境フォルダを作成できませんでした。".to_string());
    }
    // uv の実行ログ(失敗診断用)。data_dir/logs 配下でアンインストール時に一括削除される。
    // 試行ごとに作り直す(前回失敗分を残さない)。開けない場合も構築は継続する。
    let logs_dir = data_dir.join("logs");
    let _ = std::fs::create_dir_all(&logs_dir);
    let uv_log = logs_dir.join("backend-venv-setup.log");
    let _ = std::fs::write(&uv_log, b"");
    // backend の初回セットアップ(bootstrap.py)が uv を再取得しないよう runtime へ複製しておく。
    // 一時ファイルへコピーしてから rename で原子的に確定する。直接コピーが中断・破損すると
    // 以後の起動で exists()=true となり破損uvを使い続け恒久失敗するため(rename前の失敗なら
    // runtime_uv は作られず次回再試行される)。
    let runtime_uv = runtime.join("uv.exe");
    if !runtime_uv.exists() {
        let tmp_uv = runtime.join("uv.exe.tmp");
        if std::fs::copy(&bundled_uv, &tmp_uv).is_ok() {
            let _ = std::fs::rename(&tmp_uv, &runtime_uv);
        }
        let _ = std::fs::remove_file(&tmp_uv);
    }
    let uv = if runtime_uv.exists() {
        runtime_uv
    } else {
        bundled_uv
    };

    let uv_cache = runtime.join("uv-cache");
    let uv_python = runtime.join("uv-python");

    emit_status(
        app,
        "building-venv",
        "初回セットアップ: Python実行環境を構築しています…（ネットワーク状況により数分かかります）",
    );
    // uv venv <venv> --python 3.12 --clear
    //   - Python未導入なら uv が 3.12 を data_dir 配下へ取得する。
    //   - --clear: 前回の中断で残った不完全な venv があっても確実に作り直す
    //     (uv は既定では既存 venv があるとエラーになり、再構築で復旧できないため必須)。
    if !run_uv(
        &uv,
        &[
            OsStr::new("venv"),
            venv.as_os_str(),
            OsStr::new("--python"),
            OsStr::new("3.12"),
            OsStr::new("--clear"),
        ],
        &uv_cache,
        &uv_python,
        &uv_log,
    ) {
        return PythonPrep::Failed(
            "Python環境の構築に失敗しました。ネットワーク接続を確認のうえ、アプリを再起動してください。"
                .to_string(),
        );
    }

    emit_status(
        app,
        "installing-backend",
        "初回セットアップ: バックエンドを導入しています…",
    );
    // uv pip install --python <venv_python> <wheel> (依存は PyPI から取得)
    if !run_uv(
        &uv,
        &[
            OsStr::new("pip"),
            OsStr::new("install"),
            OsStr::new("--python"),
            venv_python.as_os_str(),
            wheel.as_os_str(),
        ],
        &uv_cache,
        &uv_python,
        &uv_log,
    ) {
        return PythonPrep::Failed(
            "バックエンドの導入に失敗しました。ネットワーク接続を確認のうえ、アプリを再起動してください。"
                .to_string(),
        );
    }

    if is_backend_venv_ready(&venv) {
        // 導入した wheel のスタンプを記録し、以後の起動での更新検出(prepare_python)に使う。
        if let Some(stamp) = wheel_stamp(&wheel) {
            let _ = std::fs::write(wheel_stamp_file(&runtime), stamp);
        }
        PythonPrep::Ready(venv_python)
    } else {
        PythonPrep::Failed("構築後にバックエンドを確認できませんでした。".to_string())
    }
}

/// 同梱 wheel の同一性スタンプ("ファイル名:サイズ")を返す。
/// 前回導入時の記録(runtime/backend-wheel.stamp)と比較してアプリ更新(wheel 差し替え)を検出する。
/// dist-info のバージョン比較だけでは「同版・内容違い」の更新(version 未bump のリリース)を
/// 検出できないため、ファイル名(版を含む)に加えてサイズも比較対象にする。
fn wheel_stamp(wheel: &Path) -> Option<String> {
    let name = wheel.file_name()?.to_str()?;
    let size = std::fs::metadata(wheel).ok()?.len();
    Some(format!("{name}:{size}"))
}

/// 導入済み wheel のスタンプ記録ファイルのパス。
fn wheel_stamp_file(runtime: &Path) -> PathBuf {
    runtime.join("backend-wheel.stamp")
}

/// 既存の backend-venv へ同梱 wheel を入れ直し、ics_backend を同梱バージョンへ更新する
/// (venv は再作成せず、依存を保ったまま ics_backend を差し替える)。
fn reinstall_backend_wheel(app: &AppHandle, venv: &Path, uv: &Path, wheel: &Path) -> PythonPrep {
    let Some(data_dir) = data_root() else {
        return PythonPrep::Failed("データフォルダの場所を特定できませんでした。".to_string());
    };
    let runtime = data_dir.join("runtime");
    let venv_python = venv.join("Scripts").join("python.exe");
    let uv_cache = runtime.join("uv-cache");
    let uv_python = runtime.join("uv-python");
    let logs_dir = data_dir.join("logs");
    let _ = std::fs::create_dir_all(&logs_dir);
    let uv_log = logs_dir.join("backend-venv-setup.log");
    emit_status(app, "updating-backend", "アプリ更新: バックエンドを更新しています…");
    // 更新版の同梱 uv を runtime へも反映する(bootstrap.py が優先使用する runtime/uv.exe が旧版の
    // まま残ると「同梱版と実行時版は同一バージョン」の前提が崩れるため)。tmp+rename で入れ替え、
    // ロック等で置換できない場合は旧版のまま継続する(致命的ではない)。
    let runtime_uv = runtime.join("uv.exe");
    let tmp_uv = runtime.join("uv.exe.tmp");
    if std::fs::copy(uv, &tmp_uv).is_ok() {
        // rename は Windows でも既存を原子的に置換する(MOVEFILE_REPLACE_EXISTING)。事前に
        // remove_file しない。remove 成功後に rename が失敗(AVロック等)すると runtime/uv.exe が
        // 消失し、bootstrap.py が uv を失って GitHub 再取得に頼る=オフラインで再セットアップ不能に
        // なる。rename 失敗時は旧 uv.exe がそのまま残る(安全側)。
        let _ = std::fs::rename(&tmp_uv, &runtime_uv);
    }
    let _ = std::fs::remove_file(&tmp_uv);
    // --reinstall-package: 同版(version 未bump)の wheel でも ics_backend を確実に入れ替える
    // (無指定だと同版は「導入済み」としてスキップされ、更新内容が反映されない)。
    if !run_uv(
        uv,
        &[
            OsStr::new("pip"),
            OsStr::new("install"),
            OsStr::new("--reinstall-package"),
            OsStr::new("ics_backend"),
            OsStr::new("--python"),
            venv_python.as_os_str(),
            wheel.as_os_str(),
        ],
        &uv_cache,
        &uv_python,
        &uv_log,
    ) {
        return PythonPrep::Failed(
            "バックエンドの更新に失敗しました。ネットワーク接続を確認のうえ、アプリを再起動してください。"
                .to_string(),
        );
    }
    if is_backend_venv_ready(venv) {
        // 更新に使った wheel のスタンプを記録し、次回以降の不要な再導入を抑止する。
        if let Some(stamp) = wheel_stamp(wheel) {
            let _ = std::fs::write(wheel_stamp_file(&runtime), stamp);
        }
        PythonPrep::Ready(venv_python)
    } else {
        PythonPrep::Failed("更新後にバックエンドを確認できませんでした。".to_string())
    }
}

/// backend を起動する Python 実行ファイルを解決する(必要なら構築する)。
///
/// 優先順:
///   1. 環境変数 ICS_BACKEND_PYTHON (明示指定)
///   2. 構築済みの本番 backend-venv (data_dir 配下・同梱wheelのスタンプが変われば入れ直す)
///   3. 開発時の <repo>/backend/.venv (デバッグビルドのみ)
///   4. クリーンWindows: 同梱 uv+wheel から本番 backend-venv を構築(初回のみ・数分)
fn prepare_python(app: &AppHandle) -> PythonPrep {
    // 1. 環境変数による明示指定(最優先)
    if let Ok(explicit) = std::env::var("ICS_BACKEND_PYTHON") {
        let path = PathBuf::from(explicit);
        if path.exists() {
            return PythonPrep::Ready(path);
        }
    }

    // 2. 構築済みの本番 backend-venv(python.exe と ics_backend パッケージが揃っている場合のみ)
    if let Some(root) = data_root() {
        let venv = root.join("runtime").join("backend-venv");
        if is_backend_venv_ready(&venv) {
            // アプリ更新時は installer が data_dir を保持するため旧 backend-venv が残る。同梱 wheel の
            // スタンプ(ファイル名+サイズ)が前回導入時の記録と異なる場合は wheel を入れ直し、新フロント/
            // 新wheelとの齟齬(更新後に旧backendが起動しAPI契約不整合になる)を防ぐ。バージョン比較では
            // 「同版・内容違い」の更新(version 未bump のリリース)を検出できないためスタンプで比較する。
            // 同梱物が無い(開発ビルド)場合はそのまま使う。
            let mut broken_by_update = false;
            if let Some((uv, wheel)) = locate_bundled_bootstrap(app) {
                let runtime = root.join("runtime");
                let want = wheel_stamp(&wheel);
                let have = std::fs::read_to_string(wheel_stamp_file(&runtime)).ok();
                if want.is_some() && want != have {
                    match reinstall_backend_wheel(app, &venv, &uv, &wheel) {
                        PythonPrep::Ready(python) => return PythonPrep::Ready(python),
                        _ => {
                            // reinstall は既存 ics_backend を除去してから入れ直す非原子的操作になりうる。
                            // 失敗後に venv がまだ健全(非破壊失敗=オフライン/AVロック等)なら、起動可能な
                            // 旧 backend で継続する(スタンプ未更新のため次回再試行で自己回復)。しかし旧
                            // ics_backend が除去/破損して健全でない場合、壊れた venv を Ready で返すと spawn は
                            // 成功しても import 失敗で即死し、誤った『ポート確保失敗』表示になる。この場合は
                            // Ready を返さず下の step4(build_backend_venv)で完全再構築へ委ねる。
                            if is_backend_venv_ready(&venv) {
                                eprintln!("警告: バックエンドの更新に失敗。既存環境で起動を継続します");
                            } else {
                                eprintln!("警告: バックエンド更新に失敗し環境が壊れました。再構築します");
                                broken_by_update = true;
                            }
                        }
                    }
                }
            }
            if !broken_by_update {
                return PythonPrep::Ready(venv.join("Scripts").join("python.exe"));
            }
            // broken_by_update のときは return せず、step4(build_backend_venv)へフォールスルーする。
        }
    }

    // 3. 開発時の既定(デバッグビルドのみ): <repo>/backend/.venv/Scripts/python.exe
    //    CARGO_MANIFEST_DIR はビルド機の絶対パスがバイナリへ埋め込まれるため、リリースビルドでは
    //    この分岐を一切コンパイルしない。埋め込まれた固定パスに攻撃者が置いた exe を初回起動時に
    //    実行してしまう脆弱性(CWE-427)を避けるため、開発機での利便のみを目的に debug ビルド限定とする。
    #[cfg(debug_assertions)]
    {
        let dev_python = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("..")
            .join("..")
            .join("..")
            .join("backend")
            .join(".venv")
            .join("Scripts")
            .join("python.exe");
        if dev_python.exists() {
            return PythonPrep::Ready(dev_python);
        }
    }

    // 4. クリーンWindows: 同梱物から backend-venv を構築する。
    build_backend_venv(app)
}

/// 解決済みの Python で backend(`python -m ics_backend`)を子プロセスとして起動する。
/// 起動に失敗した場合は None を返す(致命的にはしない)。
fn spawn_backend(python: &Path) -> Option<Child> {
    let mut command = Command::new(python);
    command
        .args(["-m", "ics_backend"])
        // Rust をポートの単一の真実源とし、backend を必ず同じポートで起動する。
        .env("ICS_PORT", BACKEND_PORT.to_string())
        // コンソール出力は使わず(ログはファイルへ出力)、パイプ詰まりを避けるため破棄する。
        .stdout(Stdio::null())
        .stderr(Stdio::null());
    #[cfg(windows)]
    command.creation_flags(CREATE_NO_WINDOW);

    match command.spawn() {
        Ok(child) => Some(child),
        Err(err) => {
            eprintln!("backend の起動に失敗しました: {err}");
            None
        }
    }
}

/// backend 起動監視の結果。
enum StartupResult {
    /// 猶予時間 生存を確認(bind 成功=起動継続。以降はフロントの health 待ちに委ねる)。
    Running,
    /// 猶予内に異常終了した(ポートbind失敗=WinError 10048 等)。ポート解放を待って再起動する。
    ExitedEarly,
    /// アプリ終了処理中(ExitRequested)。再起動せず監視を終える。
    ShuttingDown,
}

/// spawn 直後の backend を STARTUP_GRACE_SECS まで1秒間隔で監視し、生存継続/早期終了/終了処理中を判定する。
/// 早期終了は主にポート8787が直前セッションのbackendに保持されたままの bind 失敗で、これを検知して
/// 呼び出し側が再起動する(=フロントを「起動しています」で固着させない自己復帰)。
fn supervise_backend_startup(app: &AppHandle) -> StartupResult {
    for _ in 0..STARTUP_GRACE_SECS {
        std::thread::sleep(std::time::Duration::from_secs(1));
        if app.state::<ShuttingDown>().0.load(Ordering::SeqCst) {
            return StartupResult::ShuttingDown;
        }
        let state: State<BackendProcess> = app.state();
        let Ok(mut guard) = state.0.lock() else {
            continue; // 一時的な lock 失敗は次のtickで再確認する
        };
        match guard.as_mut() {
            // try_wait が「終了済み」を返したら早期終了(bind失敗等)。
            Some(child) => {
                if matches!(child.try_wait(), Ok(Some(_))) {
                    return StartupResult::ExitedEarly;
                }
            }
            // ExitRequested が child を take 済み=終了処理中。
            None => return StartupResult::ShuttingDown,
        }
    }
    StartupResult::Running
}

#[cfg_attr(mobile, tauri::mobile_entry_point)]
pub fn run() {
    tauri::Builder::default()
        // 単一起動プラグインは最初に登録する(Tauri 推奨)。2つ目の起動を検知したら、既存インスタンスの
        // ウィンドウを前面化し、2つ目はこのプラグインのセットアップ段階で終了する(=以降の setup で
        // backend-venv を二重構築して壊す事象を根本的に防ぐ)。
        .plugin(tauri_plugin_single_instance::init(|app, _argv, _cwd| {
            // 既存ウィンドウを可視化→最小化解除→前面化する(隠れ/最小化/背面のいずれからも復帰させる)。
            // ※Windows は背景プロセスからの前面化(SetForegroundWindow)を制限するため、他ウィンドウの
            //   背面にある場合はOS都合で最前面化しきれないことがある(最小化/非表示からの復帰は有効)。
            if let Some(window) = app.webview_windows().values().next() {
                let _ = window.show();
                let _ = window.unminimize();
                let _ = window.set_focus();
            }
        }))
        .plugin(tauri_plugin_opener::init())
        .plugin(tauri_plugin_dialog::init())
        .plugin(tauri_plugin_fs::init())
        .manage(BackendProcess(Mutex::new(None)))
        .manage(LastStatus(Mutex::new(None)))
        .manage(ShuttingDown(AtomicBool::new(false)))
        .invoke_handler(tauri::generate_handler![backend_url, backend_status])
        .setup(|app| {
            // backend の準備(初回はvenv構築でネットワーク経由・数分)と起動はブロッキングに
            // なりうるため、ウィンドウ表示を妨げないようバックグラウンドスレッドで実行する。
            // 進捗・失敗は backend-status イベントでフロントへ通知する。
            let handle = app.handle().clone();
            std::thread::spawn(move || {
                let python = match prepare_python(&handle) {
                    PythonPrep::Ready(python) => python,
                    PythonPrep::Failed(message) => {
                        eprintln!("警告: backend の Python 環境準備に失敗: {message}");
                        emit_status(&handle, "error", &message);
                        return;
                    }
                    PythonPrep::Unavailable => {
                        // 同梱物が無い(開発ビルド等)。フロントは経過時間でセットアップ表示に
                        // 切り替わり、最終的にタイムアウトで未接続を案内する。
                        eprintln!("警告: backend の Python 環境が見つかりません(同梱物なし/開発設定)");
                        return;
                    }
                };
                // Windows: backend(とそれが起動する ComfyUI)を Job に入れ、desktop.exe の終了
                // (正常/クラッシュ/強制終了のいずれでも)で確実に道連れ終了させる。これにより
                // 孤児化した backend が data_dir をロックし、アンインストールで消し残る事象を防ぐ。
                // Job は一度だけ作成して保持し、再起動のたびに新しい子を同じ Job に割り当てる。
                #[cfg(windows)]
                match create_kill_on_close_job() {
                    Some(job) => {
                        handle.manage(job);
                    }
                    None => eprintln!("警告: backend の Job 作成に失敗(ExitRequested の停止に委ねる)"),
                }

                // backend を起動し、起動直後に異常終了(ポート8787のbind失敗=WinError 10048 等)したら
                // ポート解放を待って再起動する。アプリ再起動時に直前セッションの backend が 8787 を
                // 保持したままでも、解放後に bind 成功して自己復帰する(フロントは "starting" 再送で
                // ポーリングを再開する)。上限を超えたら error 通知して固着を避ける。
                let mut relaunches: u32 = 0;
                loop {
                    // 終了処理中(ExitRequested)なら新規spawnしない。バックオフsleep中に終了要求が来た
                    // 場合に、道連れ対象の backend を余計に起動してポートを奪う/掃除を増やすのを防ぐ。
                    if handle.state::<ShuttingDown>().0.load(Ordering::SeqCst) {
                        return;
                    }
                    let Some(child) = spawn_backend(&python) else {
                        emit_status(
                            &handle,
                            "error",
                            "バックエンドの起動に失敗しました。アプリを再起動してください。",
                        );
                        return;
                    };
                    #[cfg(windows)]
                    if let Some(job) = handle.try_state::<BackendJob>() {
                        assign_child_to_job(job.0, &child);
                    }
                    // 子プロセスを共有状態へ格納する(ExitRequested での停止対象にする)。lock の一時値が
                    // state より長く生きないよう、guard は if-let ブロック内で使い切る。
                    let state: State<BackendProcess> = handle.state();
                    if let Ok(mut guard) = state.0.lock() {
                        *guard = Some(child);
                    }
                    drop(state);
                    emit_status(&handle, "starting", "バックエンドを起動しています…");

                    match supervise_backend_startup(&handle) {
                        // 起動継続。以降の準備完了確認(/health)はフロントに委ね、監視スレッドは終える。
                        StartupResult::Running => break,
                        // アプリ終了処理中。再起動しない。
                        StartupResult::ShuttingDown => return,
                        // 早期終了(bind失敗等)。上限までポート解放を待って再起動する。
                        StartupResult::ExitedEarly => {
                            // 死んだ子を state から外す。バックオフ中に ExitRequested が走っても、
                            // 終了済み(場合により再利用された)PID を taskkill しないようにする。
                            if let Ok(mut guard) = handle.state::<BackendProcess>().0.lock() {
                                *guard = None;
                            }
                            relaunches += 1;
                            if relaunches > MAX_BACKEND_RELAUNCHES {
                                emit_status(
                                    &handle,
                                    "error",
                                    "バックエンドがポート8787を確保できませんでした。他プロセスの終了を待つか、アプリを再起動してください。",
                                );
                                return;
                            }
                            // ポート解放待ちのバックオフ(2秒→最大15秒)。再試行中もフロントを固着させない
                            // よう starting を維持する(error 化していても backend-status で復帰する)。
                            let backoff = std::cmp::min(2 + u64::from(relaunches), 15);
                            emit_status(
                                &handle,
                                "starting",
                                "バックエンドの起動を再試行しています…(ポート解放待ち)",
                            );
                            std::thread::sleep(std::time::Duration::from_secs(backoff));
                        }
                    }
                }
            });
            Ok(())
        })
        .build(tauri::generate_context!())
        .expect("Tauri アプリの初期化に失敗しました")
        .run(|app_handle, event| {
            // アプリ終了要求時に backend 子プロセスを停止する。
            if let RunEvent::ExitRequested { .. } = event {
                // 起動監視スレッドが「意図的な kill」を早期異常終了と誤認して再spawnしないよう、
                // 終了処理中フラグを先に立てる。
                app_handle
                    .state::<ShuttingDown>()
                    .0
                    .store(true, Ordering::SeqCst);
                let state: State<BackendProcess> = app_handle.state();
                // lock の一時値が state より長く生きないよう let-else で即座に取り出す。
                let Ok(mut guard) = state.0.lock() else {
                    return;
                };
                if let Some(mut child) = guard.take() {
                    // backend だけを kill すると、その子プロセスである ComfyUI(VRAMを占有)が
                    // 孤児として残る。Windows ではプロセスツリーごと終了させる。
                    #[cfg(windows)]
                    {
                        let _ = Command::new("taskkill")
                            .arg("/T")
                            .arg("/F")
                            .arg("/PID")
                            .arg(child.id().to_string())
                            .creation_flags(CREATE_NO_WINDOW)
                            .status();
                    }
                    let _ = child.kill();
                }
            }
        });
}
