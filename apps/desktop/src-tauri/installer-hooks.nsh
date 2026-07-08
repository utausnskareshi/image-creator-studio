; Image Creator Studio - NSIS インストーラフック
; アプリが構築/ダウンロードした data_dir(標準テンプレートは関知しない独自パス)を、データ削除選択時に
; 掃除し、完全アンインストール(痕跡を残さない)を実現する。加えて未チェック時の後処理を精緻化する:
;  [1] publisher レジストリキー(Software\<publisher>)は常に削除、[2] WebView2(BUNDLEID配下)はデータ削除
;  判断(チェック/サイレント/パッシブ)時のみ削除し未チェックでは残す、[3] 親フォルダは作成者判別不能のため
;  触れない(ユーザ誤削除防止)。
; data_dir は %LOCALAPPDATA%\ImageCreatorStudio(uv/ComfyUI/PyTorch/モデル/生成物/キャッシュ/ログ)。

!macro NSIS_HOOK_POSTINSTALL
  ; Tauri 標準テンプレートは InstallLocation をダブルクォート付き("...")で書き込む。UninstallString は
  ; コマンドラインのためクォートが正しいが、InstallLocation は Microsoft 規約上「素のディレクトリパス」で
  ; あるべきで、クォート付きだと第三者アンインストール管理ツールや点検スクリプトが Test-Path/削除対象
  ; 解決で誤る。素パスへ上書きして正規化する。
  ; ※本アプリのアンインストーラ自身は $INSTDIR および MANUPRODUCTKEY(いずれも素パス)で削除対象を決める
  ;   ため、この値は削除処理には影響しない(表示・第三者ツール互換のための正規化)。
  WriteRegStr SHCTX "${UNINSTKEY}" "InstallLocation" "$INSTDIR"
!macroend

!macro NSIS_HOOK_PREUNINSTALL
  ; 起動中のアンインストールに備え、$INSTDIR 配下および data_dir 配下から起動しているプロセス
  ; (本アプリの desktop.exe とその子: 内蔵backend python / ComfyUI、孤児化した venv 内プロセス)を
  ; ツリーごと終了し、ファイルロックを解放する(ロックが残ると data_dir を削除しきれず空殻が残る)。
  ; イメージ名(desktop.exe)での taskkill は同名の無関係アプリを巻き込むため、ExecutablePath の
  ; 前方一致で対象を絞る。設計上の要点:
  ;  - 対象ルートは .ps1 への「引数」で渡す(Windows のパスに " は使えないため常に安全。スクリプトへ
  ;    文字列を埋め込むと ' を含むパスで PS が構文エラーになり、キルが丸ごと無効化される)。
  ;  - uninstall.exe は除外する。アップグレード時(Tauri installer.nsi は旧 uninstall.exe を _?= 付きで
  ;    $INSTDIR 内のまま実行する)に、実行中のアンインストーラ自身を kill すると更新が必ず失敗する。
  ;  - TrimEnd で末尾の \ を除去し、ルート(例 "D:\")級の短いパス(3文字未満)は対象外にする
  ;    (ドライブ直下へのインストール等で無関係プロセスを大量に巻き込まない安全弁)。
  Push $R9
  FileOpen $R9 "$TEMP\ics_kill.ps1" w
  FileWrite $R9 "$$roots = @()$\r$\n"
  FileWrite $R9 "foreach ($$a in $$args) {$\r$\n"
  FileWrite $R9 "  $$p = ([string]$$a).TrimEnd([char]92, [char]34)$\r$\n"
  FileWrite $R9 "  if ($$p.Length -ge 3) { $$roots += ($$p + [char]92) }$\r$\n"
  FileWrite $R9 "}$\r$\n"
  FileWrite $R9 "foreach ($$proc in (Get-CimInstance Win32_Process)) {$\r$\n"
  FileWrite $R9 "  $$path = $$proc.ExecutablePath$\r$\n"
  FileWrite $R9 "  if (-not $$path) { continue }$\r$\n"
  FileWrite $R9 "  if ($$proc.Name -ieq 'uninstall.exe') { continue }$\r$\n"
  FileWrite $R9 "  foreach ($$root in $$roots) {$\r$\n"
  FileWrite $R9 "    if ($$path.StartsWith($$root, [System.StringComparison]::OrdinalIgnoreCase)) {$\r$\n"
  FileWrite $R9 "      & taskkill /F /T /PID $$proc.ProcessId$\r$\n"
  FileWrite $R9 "      break$\r$\n"
  FileWrite $R9 "    }$\r$\n"
  FileWrite $R9 "  }$\r$\n"
  FileWrite $R9 "}$\r$\n"
  FileClose $R9
  Pop $R9
  nsExec::Exec '"$SYSDIR\WindowsPowerShell\v1.0\powershell.exe" -NonInteractive -NoProfile -ExecutionPolicy Bypass -File "$TEMP\ics_kill.ps1" "$INSTDIR" "$LOCALAPPDATA\ImageCreatorStudio"'
  Pop $0
  Delete "$TEMP\ics_kill.ps1"
  ; ハンドル解放を待ってから削除へ進む。内蔵backend/ComfyUI(子プロセス)は desktop.exe を
  ; KILL_ON_JOB_CLOSE の Job で終了させる設計(lib.rs)だが、終了とファイルハンドル解放には
  ; わずかな猶予が要るため、待機時間を確保する(短すぎると data_dir 削除が一部失敗する)。
  Sleep 3000
!macroend

!macro NSIS_HOOK_POSTUNINSTALL
  ; 更新(/UPDATE で $UpdateMode=1)時はユーザーデータを保持し、完全アンインストール時のみ削除する。
  ; (更新のたびにモデル/生成物/WebView2データが消える・確認ダイアログが出るのを防ぐ)
  ${If} $UpdateMode <> 1
    ; [1] レジストリはデータ削除チェックの有無に関わらず常に完全削除する(保持対象は data_dir と
    ; WebView2 のフォルダのみ)。Tauri 標準の Uninstall キーとは別に残る publisher 名のアプリキー
    ; (HKCU\Software\<publisher> = Software\${MANUFACTURER})を配下ごと掃除する。更新($UpdateMode=1)
    ; 時は本ブロックごとスキップされるため設定は保持される。
    DeleteRegKey SHCTX "Software\${MANUFACTURER}"
    Push $R0
    ; data_dir(モデル/PyTorch/runtime、数GB)の削除可否の判定:
    ; - 対話アンインストール: 標準アンインストーラの確認ページに表示される「アプリケーションデータを
    ;   削除する」チェックボックス($DeleteAppDataCheckboxState)に従う。未チェック(既定)=保持のため、
    ;   通常の更新(=プレーン再インストール・対話実行・既定未チェック)ではモデルを保持して再利用できる
    ;   (独自の二段目 MessageBox を廃止=二重確認の分かりにくさと更新時の誤削除を解消)。
    ; - サイレント(/S)/パッシブ(/P): 確認ページが出ず $DeleteAppDataCheckboxState が設定されない
    ;   (未設定=0扱い)。完全アンインストール要件(痕跡ゼロ)を満たすよう既定で削除する。これを削除しないと
    ;   スクリプト/企業配布・第三者アンインストール管理ツール経由の /S・/P 削除で数GBが恒久残留する。
    ;   ※本アプリは自動更新経路が無く通常の更新は対話実行のため、/S・/P が『更新目的の再インストール』
    ;     である事例は限定的(その場合モデルは消えるが再DLで復旧可能)。
    StrCpy $R0 "0"  ; 0=データ保持, 1=データ削除
    ${If} $DeleteAppDataCheckboxState = 1
    ${OrIf} ${Silent}
    ${OrIf} $PassiveMode = 1
      StrCpy $R0 "1"
      ; まず即時に削除する(モデル等の大部分を素早く消す)。ログ等がロック中で残った分は後段の
      ; 分離プロセスで再試行するため、ここでの残置は許容する。
      RMDir /r "$LOCALAPPDATA\ImageCreatorStudio"
      ; [2] WebView2 等の BUNDLEID 配下ユーザーデータ(%LOCALAPPDATA%\app.imagecreatorstudio および
      ; %APPDATA%\app.imagecreatorstudio)も、データ削除判断($R0=1)に合わせて削除する。Tauri 標準テンプレート
      ; (installer.nsi 842/843行の `RmDir /r "$APPDATA\${BUNDLEID}"` と `..."$LOCALAPPDATA\${BUNDLEID}"`)は
      ; 対話の「データ削除」チェック($DeleteAppDataCheckboxState=1)にのみ従い、/S・/P では確認ページが出ず
      ; 実行されない。痕跡ゼロ要件を満たすため、サイレント/パッシブを含む $R0=1 の全経路で本フックでも同じ2
      ; フォルダを削除する。対話チェック時は Tauri が本フックより前(842/843)に削除済みのため、ここの RMDir は
      ; 無害な空振りになる。未チェック(既定)時は $R0=0 でどちらも削除せず data_dir と同様に保持する(以前は本
      ; フックが無条件削除して未チェックでも WebView2 が消えていた不具合の修正。プロセスは PREUNINSTALL の
      ; taskkill /T で desktop.exe ツリーごと終了済みのため、ハンドルは解放されている)。
      RMDir /r "$APPDATA\${BUNDLEID}"
      RMDir /r "$LOCALAPPDATA\${BUNDLEID}"
    ${EndIf}
    ; data_dir(%LOCALAPPDATA%\ImageCreatorStudio)は BUNDLEID と別パスのため上の data_dir 行で削除する。
    ; uninstaller.exe は $INSTDIR 上で実行中のため自プロセスからは空の $INSTDIR を消せず、
    ; ロック中のログ(backend.log)等も即時削除に失敗しうる(従来 空フォルダ/logs が残っていた)。
    ; 従来はインライン cmd を Exec していたが、`&`/`>`/`()`/`%` のエスケープが脆く実行されない事例が
    ; あったため、掃除処理を %TEMP% の .bat に書き出して確実に実行する(バッチは末尾で自己削除する)。
    ; 1秒間隔で最大~60秒、ロック解放/uninstaller自己削除を待って再試行し、対象が消えたら早期終了する。
    ; 同梱リソース($INSTDIR\resources: uv.exe 64MB/wheel)は標準アンインストーラの取りこぼしに備え
    ; rmdir /s /q で確実に消す(アプリ専用サブフォルダのため安全)。その上で $INSTDIR は rmdir(空専用)で
    ; 消し、無関係なファイルがあるフォルダは残す(共有フォルダ誤削除を避ける)。親フォルダ(1つ上)は
    ; 作成者を判別できないため触れない([3] の理由は下記)。
    ; データ削除選択時のみ rmdir /s /q で data_dir を消す(保持選択時は data_dir に触れない)。
    Push $R1
    Push $R2
    ; $INSTDIR は生パスを隣接ファイルへ書き出し、.bat 側で set /p によりリテラル読込する。cmd に直接
    ; 埋め込むと、パスに % を含む場合(% を含む選択パス等)に %...% が変数展開され、誤ったパスを削除しに
    ; 行く不具合になる。set /p はファイル内容を展開しないため生パスをそのまま扱える。
    FileOpen $R1 "$TEMP\ics_cleanup_inst.txt" w
    FileWrite $R1 "$INSTDIR"
    FileClose $R1
    ; NSIS(Unicode) の FileWrite は ANSI(ACP) で書く一方、cmd の set /p はリダイレクト入力を
    ; コンソール(OEM)コードページで解釈する。日本語環境は両者一致(932)だが、西欧環境
    ; (ACP=1252/OEM=850)ではアクセント文字を含むパスが化けて掃除が空振りするため、
    ; バッチ先頭でコンソールを ACP へ合わせる(バッチ本体は ASCII のみで chcp 後も安全)。
    System::Call "kernel32::GetACP() i .R2"
    FileOpen $R1 "$TEMP\ics_cleanup.bat" w
    FileWrite $R1 "@echo off$\r$\n"
    FileWrite $R1 "setlocal$\r$\n"
    FileWrite $R1 "chcp $R2 >nul$\r$\n"
    ; インストール先(生パス)を隣接ファイルからリテラル取得する(%~dp0 = この bat の置き場 = %TEMP%)。
    FileWrite $R1 'set /p "INST=" < "%~dp0ics_cleanup_inst.txt"$\r$\n'
    ; [3] 親フォルダ(ユーザ選択パスの1つ上)には触れない。Tauri のインストールフックは SetOutPath
    ; (親フォルダを作成する)より後に走るため、インストール時点で親が「ユーザ事前作成」か「インストーラ
    ; 作成」かを確実に判別できない。ユーザが事前作成した親フォルダを誤って削除する事故(実機で
    ; C:\ImageCreatorStudio が消えた)を防ぐため、親には一切触れない(インストーラが作成した空の親が
    ; 残ることはあるが無害。ユーザデータ喪失を避ける安全側に倒す)。$INSTDIR 自体は下で空削除する。
    FileWrite $R1 "for /l %%x in (1,1,60) do ($\r$\n"
    ; 再インストール/アップグレード(installer は旧アンインストーラの実行後、同じ $INSTDIR へ新版を
    ; コピーする)を検出したら即終了する。これが無いと本ループが最大60秒、新インストールの resources/
    ; backend-bootstrap を毎秒削除し続け、更新直後の初回セットアップを壊す。desktop.exe は
    ; アンインストール本体が本フックより前に削除するため、存在=新版のコピー開始とみなせる。
    FileWrite $R1 '  if defined INST if exist "%INST%\desktop.exe" goto ics_done$\r$\n'
    FileWrite $R1 "  ping 127.0.0.1 -n 2 >nul$\r$\n"
    ${If} $R0 == "1"
      ; data_dir は cmd 自身の %LOCALAPPDATA% で参照する(cmd の変数展開は単一パスのため、展開後の
      ; 値にさらに % が含まれても再展開されず、ユーザ名に % を含む環境でも安全)。
      FileWrite $R1 '  rmdir /s /q "%LOCALAPPDATA%\ImageCreatorStudio" 2>nul$\r$\n'
    ${EndIf}
    ; 同梱リソース(uv.exe/wheel)をアプリ専用フォルダごと確実に除去($INSTDIR全体の強制削除は避ける)。
    ; 配置は Tauri 既定で $INSTDIR\resources\backend-bootstrap\ だが、レイアウト差異に備えて
    ; lib.rs の探索候補(resources\backend-bootstrap と backend-bootstrap)双方の親を対象にする。
    ; INST 未取得(読込失敗)時に "\resources" 等の誤ったルート相対パスを消しに行かないよう
    ; if defined INST で守る。
    FileWrite $R1 '  if defined INST rmdir /s /q "%INST%\resources" 2>nul$\r$\n'
    FileWrite $R1 '  if defined INST rmdir /s /q "%INST%\backend-bootstrap" 2>nul$\r$\n'
    FileWrite $R1 '  if defined INST rmdir "%INST%" 2>nul$\r$\n'
    ; ループ終了判定も他の削除行と同様に if defined INST で守る(INST 読込失敗時に %INST% が空へ
    ; 展開され `if not exist ""` が真になって、保持モードで初回反復即 ics_done に抜け、resources 等の
    ; リトライ(最大60回)を空振りさせるのを防ぐ)。INST 未定義時は for /l の上限で自然終了する。
    ${If} $R0 == "1"
      FileWrite $R1 '  if defined INST if not exist "%INST%" if not exist "%LOCALAPPDATA%\ImageCreatorStudio" goto ics_done$\r$\n'
    ${Else}
      FileWrite $R1 '  if defined INST if not exist "%INST%" goto ics_done$\r$\n'
    ${EndIf}
    FileWrite $R1 ")$\r$\n"
    FileWrite $R1 ":ics_done$\r$\n"
    ; 隣接生成物(inst.txt / vbs)と自身を掃除する。%~dp0 基準で %TEMP% の変数展開に依存しない。
    FileWrite $R1 'del /q "%~dp0ics_cleanup_inst.txt" 2>nul$\r$\n'
    FileWrite $R1 'del /q "%~dp0ics_cleanup.vbs" 2>nul$\r$\n'
    FileWrite $R1 'del /q "%~f0"$\r$\n'
    FileClose $R1
    ; コンソール窓を出さずにバッチを起動する VBS ラッパ。従来は cmd を直接 Exec したため掃除中
    ; (最大~60秒)にコンソール窓が見えていた。WScript.Shell.Run の windowStyle=0(非表示)・
    ; 非同期(False)で .bat を隠しウィンドウ実行する。wscript はUIを持たず起動後すぐ終了し、
    ; .bat は完了時に .vbs と自身を削除する(痕跡を残さない)。
    FileOpen $R1 "$TEMP\ics_cleanup.vbs" w
    FileWrite $R1 'CreateObject("WScript.Shell").Run """$TEMP\ics_cleanup.bat""", 0, False$\r$\n'
    FileClose $R1
    Exec '"$SYSDIR\wscript.exe" "$TEMP\ics_cleanup.vbs"'
    Pop $R2
    Pop $R1
    Pop $R0
  ${EndIf}
!macroend
