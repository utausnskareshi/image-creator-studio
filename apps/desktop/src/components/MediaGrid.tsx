import type { MediaItem } from "../lib/useGenerationJob";

/** 生成結果(画像/動画)を kind に応じて <img>/<video> で出し分けて表示する。 */
export function MediaGrid({
  media,
  running,
  emptyText,
}: {
  media: MediaItem[];
  running: boolean;
  emptyText: string;
}) {
  return (
    <div className="card gen-result">
      {running && <p className="view-desc">生成中… (初回はモデル読み込みに時間がかかります)</p>}
      {!running && media.length === 0 && <p className="view-desc">{emptyText}</p>}
      <div className="result-grid">
        {media.map((item, i) =>
          item.kind === "video" ? (
            <video key={item.url} src={item.url} controls className="result-img">
              <track kind="captions" />
            </video>
          ) : (
            <img key={item.url} src={item.url} alt={`結果 ${i + 1}`} className="result-img" />
          ),
        )}
      </div>
    </div>
  );
}
