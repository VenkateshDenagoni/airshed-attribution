import { useEffect, useRef } from "react";
import * as echarts from "echarts/core";
import { SankeyChart } from "echarts/charts";
import { TooltipComponent } from "echarts/components";
import { CanvasRenderer } from "echarts/renderers";
import type { SankeyLink, SankeyNode } from "../api/client";

echarts.use([SankeyChart, TooltipComponent, CanvasRenderer]);

interface SankeyFlowProps {
  nodes: SankeyNode[];
  links: SankeyLink[];
  titleSuffix?: string;
  driverMode?: string;
  onSelectLink: (link: SankeyLink) => void;
}

const NODE_COLORS: Record<string, string> = {
  "Regional Drift": "#6366f1",
  Transport: "#f59e0b",
  Industry: "#ef4444",
  "Dust & Const.": "#eab308",
  "Waste Burning": "#ec4899",
  "DG Sets": "#a855f7",
  Residential: "#14b8a6",
  "Brick Kilns": "#f97316",
  "Other Local": "#64748b",
  "Primary Fine PM": "#38bdf8",
  "Black Carbon (EC)": "#94a3b8",
  "Organic PM (POA)": "#22c55e",
  "Secondary Aerosols": "#818cf8",
};

export function SankeyFlow({ nodes, links, titleSuffix, driverMode, onSelectLink }: SankeyFlowProps) {
  const chartRef = useRef<HTMLDivElement | null>(null);
  const instanceRef = useRef<ReturnType<typeof echarts.init> | null>(null);

  useEffect(() => {
    if (!chartRef.current) return;
    const chart = echarts.init(chartRef.current);
    instanceRef.current = chart;

    const handleResize = () => chart.resize();
    window.addEventListener("resize", handleResize);
    return () => {
      window.removeEventListener("resize", handleResize);
      chart.dispose();
      instanceRef.current = null;
    };
  }, []);

  useEffect(() => {
    const chart = instanceRef.current;
    if (!chart || nodes.length === 0 || links.length === 0) return;

    const coloredNodes = nodes.map((n) => ({
      name: n.name,
      itemStyle: {
        color: NODE_COLORS[n.name] ?? (n.category === "aqi" ? "#10b981" : "#38bdf8"),
        borderRadius: 3,
      },
    }));

    chart.setOption({
      backgroundColor: "transparent",
      tooltip: {
        trigger: "item",
        triggerOn: "mousemove",
        confine: true,
        backgroundColor: "rgba(11, 17, 32, 0.96)",
        borderColor: "rgba(56, 189, 248, 0.35)",
        borderWidth: 1,
        textStyle: { color: "#e2e8f0", fontSize: 12 },
        formatter: (params: unknown) => {
          const p = params as { dataType?: string; data?: SankeyLink & { name?: string } };
          if (p.dataType === "edge" && p.data) {
            const lk = p.data;
            const driverHtml = (lk.drivers ?? [])
              .slice(0, 3)
              .map((d) => `<li>${d.explanation}</li>`)
              .join("");
            return `
              <div style="max-width:290px;white-space:normal">
                <strong>${lk.source} → ${lk.target}</strong><br/>
                Flow: <b>${lk.value.toFixed(2)} µg/m³</b> (±${lk.plus_minus_pct.toFixed(1)}%)<br/>
                90% CI: ${lk.ci_low_ug.toFixed(2)} – ${lk.ci_high_ug.toFixed(2)} µg/m³
                ${driverHtml ? `<ul style="margin:6px 0 0;padding-left:16px">${driverHtml}</ul>` : ""}
              </div>
            `;
          }
          const nd = nodes.find((x) => x.name === p.data?.name);
          if (!nd) return "";
          const ci =
            nd.plus_minus_pct != null ? ` (±${nd.plus_minus_pct.toFixed(1)}%)` : "";
          return `<strong>${nd.name}</strong><br/>Contribution: <b>${nd.value.toFixed(2)} µg/m³</b>${ci}`;
        },
      },
      series: [
        {
          type: "sankey",
          animation: false,
          left: 8,
          right: 158,
          top: 8,
          bottom: 8,
          nodeWidth: 12,
          nodeGap: 12,
          nodeAlign: "justify",
          layoutIterations: 0,
          emphasis: { focus: "adjacency" },
          data: coloredNodes,
          links: links.map((l) => ({ ...l })),
          label: {
            color: "#f1f5f9",
            fontSize: 11,
            fontWeight: 500,
            textBorderColor: "#090d16",
            textBorderWidth: 2.5,
            overflow: "truncate",
            formatter: (param: { name: string }) => {
              const nd = nodes.find((x) => x.name === param.name);
              if (!nd) return param.name;
              const band = nd.plus_minus_pct != null ? ` ±${nd.plus_minus_pct.toFixed(0)}%` : "";
              return `${param.name} (${nd.value.toFixed(1)}${band})`;
            },
          },
          lineStyle: { color: "gradient", curveness: 0.46, opacity: 0.45 },
        },
      ],
    });

    chart.off("click");
    chart.off("mouseover");
    const emitLink = (params: unknown) => {
      const p = params as { dataType?: string; data?: SankeyLink };
      if (p.dataType === "edge" && p.data) onSelectLink(p.data);
    };
    chart.on("click", emitLink);
    chart.on("mouseover", emitLink);
  }, [nodes, links, onSelectLink]);

  return (
    <div className="card">
      <div className="card-header">
        <h2>Source → Species → Receptor AQI {titleSuffix ? `(${titleSuffix})` : ""}</h2>
        <span className="badge">
          {driverMode === "cams_weather_heuristic"
            ? "CAMS + Meteo · 90% CI"
            : "TreeSHAP + 90% CI"}
        </span>
      </div>
      <div ref={chartRef} className="sankey-box" />
    </div>
  );
}
