import fs from "node:fs";
import path from "node:path";
import { ShowcaseClient } from "@/components/ShowcaseClient";
import type { ShowcasePayload } from "@/types/mmhd";

function loadSummaryData(): Pick<ShowcasePayload, "metrics" | "ood"> {
  const filePath = path.join(process.cwd(), "public", "data", "mmhd_showcase.json");
  const raw = fs.readFileSync(filePath, "utf-8");
  const parsed = JSON.parse(raw) as ShowcasePayload;
  return {
    metrics: parsed.metrics,
    ood: parsed.ood,
  };
}

export default function HomePage() {
  const { metrics, ood } = loadSummaryData();
  return <ShowcaseClient metrics={metrics} ood={ood} />;
}
