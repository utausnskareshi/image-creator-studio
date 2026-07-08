import { viewLabel } from "../lib/viewModels";

/**
 * ヘルプ画面。アプリの概要・各画面の使い方・制限事項・著作権注意・インストール/アンインストール・
 * トラブル対応をまとめて表示する静的な案内(モデル/エンジン非依存で常時閲覧可能)。
 * 参照値(画面ラベル等)は viewModels と一致させ、UI変更時のズレを避ける。
 */
export function HelpView() {
  return (
    <div className="view">
      <h1 className="view-title">❓ ヘルプ</h1>
      <p className="view-desc">
        Image Creator Studio の使い方、制限事項、著作権上の注意、インストール/アンインストール、
        トラブル対応をまとめています。
      </p>

      {/* ===== アプリの概要 ===== */}
      <div className="card">
        <h2 className="card-title">このアプリについて</h2>
        <p className="help-p">
          Image Creator Studio は、お使いのPC上(ローカル)で画像・動画を生成するデスクトップアプリです。
          生成AIエンジン(ComfyUI)と各種モデルを内蔵の隔離環境で動かし、外部の生成サービスへ画像や
          プロンプトを送信しません。日本語で書いた内容を英語プロンプトに変換するローカルAI
          (プロンプト生成AI)も同梱します。
        </p>
        <ul className="help-list">
          <li>
            <strong>完全ローカル動作</strong>:
            生成・変換はすべて手元のGPU/CPUで行います。初回セットアップとモデルのダウンロード時のみ
            インターネットに接続します。
          </li>
          <li>
            <strong>データはすべて1か所に集約</strong>: モデル・生成物・実行環境・キャッシュは
            <code>%LOCALAPPDATA%\ImageCreatorStudio</code> 配下にのみ保存され、アンインストールで
            きれいに削除できます(外部フォルダを汚しません)。
          </li>
          <li>
            <strong>8GB VRAM 目安</strong>:
            NVIDIA GPU(8GBクラス)での動作を想定してモデルを厳選しています。画像・動画生成にはGPUが
            必要です。プロンプト生成AIはCPUで動きます。
          </li>
          <li>
            <strong>対応OS</strong>: Windows(管理者権限不要のユーザーインストール)。
          </li>
        </ul>
        <p className="help-p">
          初回起動時は実行環境を自動構築します(数分・インターネット必要)。構築後、『{viewLabel("models")}』で
          使いたいモデルをダウンロードし、『{viewLabel("settings")}』でエンジンを起動すると各生成画面が
          使えるようになります。
        </p>
      </div>

      {/* ===== 基本の流れ ===== */}
      <div className="card">
        <h2 className="card-title">基本の使い方(はじめての方へ)</h2>
        <ol className="help-list">
          <li>
            『{viewLabel("models")}』で目的に合ったモデルをダウンロードします(数GB〜。ダウンロードは
            data フォルダ配下へ保存されます)。
          </li>
          <li>『{viewLabel("settings")}』で「起動」を押してエンジンを起動し、稼働状態になるまで待ちます。</li>
          <li>
            左のナビから使いたい画面を選びます。必要なモデルやエンジンが揃うとボタンが有効になります
            (不足時はボタンに「要: ○○」と表示されます)。
          </li>
          <li>
            各生成画面では、上部の「AIプロンプト補助」に日本語で内容を入力すると、英語のプロンプトへ
            変換できます(任意)。生成ボタンで実行し、結果は『{viewLabel("files")}』でも確認できます。
          </li>
        </ol>
        <p className="help-p help-note">
          ヒント: ナビ項目がグレー表示のときは、必要なモデルが未導入か、エンジンが未起動です。ボタンに
          マウスを合わせると不足している要件が表示されます。
        </p>
      </div>

      {/* ===== 各画面の使い方 ===== */}
      <div className="card">
        <h2 className="card-title">各画面の詳しい使い方</h2>
        <dl className="help-dl">
          <dt>🖼 {viewLabel("generate")}</dt>
          <dd>
            テキスト(プロンプト)から画像を作ります(text-to-image)。チェックポイント(SDXL / FLUX /
            Z-Image のいずれか)が必要です。モデルの系統により推奨のステップ数/CFGが自動調整されます
            (Turbo系は少ステップ・低CFG)。定型のプリセットも選べます。
          </dd>

          <dt>🔁 {viewLabel("img2img")}</dt>
          <dd>
            元画像とプロンプトから、雰囲気を変えた画像を作ります。「変化量(denoise)」を上げるほど
            元画像から離れます。チェックポイントが必要です。
          </dd>

          <dt>🧍 {viewLabel("pose")}</dt>
          <dd>
            参照画像の姿勢(ポーズ)を抽出し、その姿勢で新しい画像を生成します(ControlNet)。
            <strong>SDXL専用</strong>で、SDXL Union ControlNet と DWPose 姿勢検出モデルの導入が必要です。
          </dd>

          <dt>🧑 {viewLabel("face")}</dt>
          <dd>
            参照した顔の同一性を保ったまま生成します(InstantID)。<strong>SDXL専用</strong>で、InstantID
            一式(ip-adapter / ControlNet / InsightFace)が必要です。
            <span className="help-inline-note">
              参照画像は顔が画面いっぱいの極端なクローズアップだと検出に失敗しやすいため、頭〜胸が写る
              中景の写真を使うと安定します(「No face detected」と出るときはこれが原因のことが多いです)。
            </span>
          </dd>

          <dt>🎞 {viewLabel("i2v")}</dt>
          <dd>
            静止画から短い動画を生成します(Image-to-Video)。Wan2.2 動画モデルが必要です。8GBでも動くよう
            オフロードして実行するため、生成には時間がかかります。
          </dd>

          <dt>🔍 {viewLabel("upscale")}</dt>
          <dd>
            画像を高解像度に拡大します。アップスケールモデル(4x-UltraSharp / RealESRGAN 等)が必要です。
            入力が大きすぎるとVRAMが不足するため、上限を超える画像は事前に縮小してください。
          </dd>

          <dt>🩹 {viewLabel("inpaint")}</dt>
          <dd>
            画像の一部をマスクで指定し、その部分だけを描き直します(インペイント)。
            <strong>SDXL専用</strong>のチェックポイントが必要です。
          </dd>

          <dt>✂ {viewLabel("removebg")}</dt>
          <dd>
            画像の背景を自動で除去します。背景除去モデル(u2net)が必要です(『{viewLabel("models")}』から導入)。
          </dd>

          <dt>🎬 {viewLabel("flipbook")}</dt>
          <dd>
            連続フレームを生成してパラパラ動画(GIF / APNG / MP4)を作ります(AnimateDiff)。
            <strong>SD1.5専用</strong>で、AnimateLCM(モーション + LoRA)と FFmpeg(動画出力)の導入が
            必要です。コマ数・FPS・出力形式・往復再生などを指定できます。
          </dd>

          <dt>🗂 {viewLabel("files")}</dt>
          <dd>
            生成した画像・動画の一覧表示・プレビュー・削除ができます。ファイルは data フォルダ配下の
            出力先に保存されます。
          </dd>

          <dt>📦 {viewLabel("models")}</dt>
          <dd>
            モデルのダウンロード/削除を行います。各カードに対応画面・サイズ・ライセンス(商用可否)・
            VRAM適合の目安を表示します。同時ダウンロードは自動的に本数を制限します(残りは待機)。
            通信が途切れても再開(レジューム)し、途中から続きをダウンロードします。
          </dd>

          <dt>⚙ {viewLabel("settings")}</dt>
          <dd>
            エンジン(ComfyUI)の起動/停止、システム情報(VRAM等)の確認、プロンプト生成AI
            (ローカルLLM)の導入/選択ができます。低メモリモードの切り替えもここで行います。
          </dd>
        </dl>
      </div>

      {/* ===== 制限事項 ===== */}
      <div className="card">
        <h2 className="card-title">制限事項</h2>
        <ul className="help-list">
          <li>画像・動画生成には NVIDIA GPU が必要です(8GB VRAM クラスを想定)。</li>
          <li>
            画面ごとに対応する系統が異なります: ポーズ変更・顔を保つ・部分修正は
            <strong>SDXL専用</strong>、パラパラ動画は <strong>SD1.5専用</strong>、動画生成は
            Wan2.2 専用です。系統が合わないモデルは選択肢に出ません。
          </li>
          <li>
            プロンプト生成AI(ローカルLLM)は<strong>CPU実行</strong>です。用途には十分ですが、GPUは
            使いません。
          </li>
          <li>
            初回セットアップとモデルのダウンロードにはインターネット接続が必要です(以降の生成は
            オフラインで動作します)。
          </li>
          <li>
            大きすぎる入力画像や高すぎる解像度はVRAM不足の原因になります。8GBでは、推奨(おすすめ)表示の
            モデルと標準的な解像度の利用をおすすめします。
          </li>
          <li>
            RTX 50 シリーズ(Blackwell)を含む新しいGPUにも対応しています。ごく新しいGPUで画像生成が
            失敗する場合は、最新版のインストーラをご利用ください。
          </li>
          <li>
            ポーズ抽出(DWPose)は環境によりCPUで動作し、その場合は処理が遅くなることがあります。
          </li>
        </ul>
      </div>

      {/* ===== 著作権・ライセンス ===== */}
      <div className="card">
        <h2 className="card-title">著作権・ライセンスに関する注意</h2>
        <ul className="help-list">
          <li>
            <strong>モデルごとのライセンス</strong>:
            各モデルには個別の利用規約(ライセンス)があります。『{viewLabel("models")}』の各カードに
            「商用可 / 商用不可」の目安を表示していますが、実際の可否・条件は各モデルの提供元の規約に
            従ってください。特に商用利用時は必ず原典のライセンスをご確認ください。
          </li>
          <li>
            <strong>生成物の責任</strong>:
            生成した画像・動画の利用はユーザーの責任で行ってください。第三者の著作物・キャラクター・
            商標・ロゴ、実在人物の肖像(肖像権/パブリシティ権)を侵害する生成・利用は行わないでください。
          </li>
          <li>
            <strong>禁止される用途</strong>:
            法令や各モデルの規約に反する用途(他者を害する内容、虚偽の人物なりすまし、違法・有害
            コンテンツの作成など)には使用しないでください。
          </li>
          <li>
            <strong>同梱コンポーネント</strong>:
            本アプリは ComfyUI や llama.cpp などのオープンソースソフトウェアを利用しています。それぞれの
            ライセンスに従います。
          </li>
        </ul>
        <p className="help-p help-note">
          本アプリおよび作者は、生成物の内容および利用に起因するいかなる損害・紛争についても責任を
          負いません。各種権利・規約の遵守はユーザーの責任となります。
        </p>
      </div>

      {/* ===== インストール / アンインストール ===== */}
      <div className="card">
        <h2 className="card-title">インストール / アンインストール</h2>
        <dl className="help-dl">
          <dt>インストール</dt>
          <dd>
            配布されたインストーラ(<code>Image Creator Studio_x.y.z_x64-setup.exe</code>)を実行します。
            管理者権限は不要です(ユーザー単位でインストールされます)。初回起動時に実行環境を自動構築
            するため、数分かかり、インターネット接続が必要です。
          </dd>

          <dt>データの保存場所</dt>
          <dd>
            モデル・生成物・実行環境・キャッシュはすべて
            <code>%LOCALAPPDATA%\ImageCreatorStudio</code> 配下に保存されます。多数のモデルを導入すると
            数十GB以上になることがあります。
          </dd>

          <dt>アンインストール</dt>
          <dd>
            Windows の「設定 &gt; アプリ &gt; インストールされているアプリ」から、または同梱の
            アンインストーラから削除します。削除時に
            <strong>「データ(モデル・生成物)も削除する」旨のチェックボックス</strong>が表示されます。
            <ul className="help-list help-sublist">
              <li>
                <strong>チェックしない</strong>: アプリ本体のみ削除し、data フォルダ(モデル・生成物)は
                残します。再インストール時にそのまま再利用できます(大容量の再ダウンロードを避けられます)。
              </li>
              <li>
                <strong>チェックする</strong>: data フォルダを含めて完全に削除します(痕跡を残しません)。
              </li>
            </ul>
          </dd>

          <dt>再インストール / 更新</dt>
          <dd>
            新しいインストーラを実行すると更新されます。データを残して更新すれば、導入済みモデルは
            そのまま使えます。
          </dd>
        </dl>
      </div>

      {/* ===== トラブル対応 ===== */}
      <div className="card">
        <h2 className="card-title">困ったときは(トラブル対応)</h2>
        <dl className="help-dl">
          <dt>「バックエンドを起動しています」から進まない</dt>
          <dd>
            初回起動時は環境構築のため数分かかります。しばらく待っても変わらない場合、アプリはポートの
            解放を待って自動的に起動を再試行します。それでも復帰しないときは、一度アプリを完全に終了して
            から再起動してください(直前のプロセスがポートを保持していた場合、終了により解放されます)。
          </dd>

          <dt>画像生成のボタンが押せない / 画面がグレー表示</dt>
          <dd>
            必要なモデルが未導入か、エンジンが未起動です。『{viewLabel("models")}』で必要モデルを導入し、
            『{viewLabel("settings")}』でエンジンを起動してください。ボタンにマウスを合わせると不足要件が
            表示されます。
          </dd>

          <dt>ダウンロードが失敗する / ボタンに戻る</dt>
          <dd>
            一時的な通信エラーが原因のことが多く、アプリは自動でリトライ・再開(レジューム)します。
            失敗表示が出た場合は、もう一度ダウンロードを押すと途中から再開します。長時間まったく進まない
            (ストール)場合は自動的に失敗扱いになるので、再度お試しください。
          </dd>

          <dt>生成が失敗する / VRAM不足のエラー</dt>
          <dd>
            他のGPUを使うアプリを閉じ、解像度や入力画像サイズを下げてお試しください。8GB環境では
            「おすすめ」表示のモデルの利用が安定します。動画生成や高解像度化は特にVRAMを使います。
          </dd>

          <dt>顔を保つで「No face detected」と出る</dt>
          <dd>
            参照画像の顔が大きすぎる(クローズアップ)と検出に失敗します。頭〜胸が写る中景の写真に
            変えてお試しください。
          </dd>

          <dt>エンジンが起動しない / 応答しない</dt>
          <dd>
            『{viewLabel("settings")}』でエンジンを一度停止してから再起動してください。改善しない場合は
            アプリを再起動してください。
          </dd>

          <dt>設定・生成物を初期化したい</dt>
          <dd>
            データを削除してアンインストール→再インストールすると初期状態に戻ります。特定のモデルだけを
            消したい場合は『{viewLabel("models")}』から個別に削除できます。
          </dd>
        </dl>
      </div>
    </div>
  );
}
