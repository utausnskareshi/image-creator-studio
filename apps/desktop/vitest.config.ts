import { defineConfig } from "vitest/config";

// フロントの純粋ロジック(viewModels 等)を Node 環境で単体テストする最小構成。
// DOM 非依存のため environment は node。本番ビルド(tsc)は tsconfig.json で *.test.ts を除外し、
// テストコードを成果物へ含めない。
export default defineConfig({
  test: {
    environment: "node",
    include: ["src/**/*.test.ts"],
  },
});
