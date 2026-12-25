import { useEffect, useMemo, useRef, useState } from "react";
import L from "leaflet";
import indiaBoundaryData from "../data/indiaBoundary.json";
import type {
  AttributionResponse,
  HealthResponse,
  IndiaOverviewResponse,
  IndiaStation,
  PollutantKey,
} from "../api/client";

interface AirshedMapProps {
  health: HealthResponse | null;
  indiaOverview: IndiaOverviewResponse | null;
  attribution: AttributionResponse | null;
  selectedLat: number;
  selectedLon: number;
  hoursAgo: number;
  pollutant: PollutantKey;
  scenarioDeltaPct?: number;
  flyTarget: { lat: number; lon: number; zoom: number; nonce: number } | null;
  onSelectCoordinate: (lat: number, lon: number, autoZoom?: boolean) => void;
  onChangeHoursAgo: (hoursAgo: number) => void;
  onChangePollutant: (p: PollutantKey) => void;
}

interface PlumeProperties {
  fetch_km?: number;
  wind_speed_ms?: number;
  pblh_m?: number;
  curved?: boolean;
  shells?: {
    mid?: number[][];
    core?: number[][];
  };
  centerline?: [number, number][];
}

const POLLUTANT_META: Record<
  PollutantKey,
  {
    label: string;
    unit: string;
    maxLbl: string;
    stops: [number, number, number, number, number, number];
    aqiBps: Array<[number, number, number, number]>;
    priorKey?: "pm2_5_tpy" | "pm10_tpy" | "no2_tpy" | "so2_tpy" | "co_tpy";
  }
> = {
  pm2_5: {
    label: "PM2.5",
    unit: "µg/m³",
    maxLbl: "250+ µg/m³",
    stops: [5, 30, 60, 120, 195, 300],
    aqiBps: [
      [0, 30, 0, 50],
      [30, 60, 51, 100],
      [60, 90, 101, 200],
      [90, 120, 201, 300],
      [120, 250, 301, 400],
      [250, 500, 401, 500],
    ],
    priorKey: "pm2_5_tpy",
  },
  pm10: {
    label: "PM10",
    unit: "µg/m³",
    maxLbl: "430+ µg/m³",
    stops: [10, 50, 100, 250, 350, 430],
    aqiBps: [
      [0, 50, 0, 50],
      [50, 100, 51, 100],
      [100, 250, 101, 200],
      [250, 350, 201, 300],
      [350, 430, 301, 400],
      [430, 600, 401, 500],
    ],
    priorKey: "pm10_tpy",
  },
  no2: {
    label: "NO₂",
    unit: "µg/m³",
    maxLbl: "280+ µg/m³",
    stops: [4, 40, 80, 180, 280, 400],
    aqiBps: [
      [0, 40, 0, 50],
      [40, 80, 51, 100],
      [80, 180, 101, 200],
      [180, 280, 201, 300],
      [280, 400, 301, 400],
      [400, 800, 401, 500],
    ],
    priorKey: "no2_tpy",
  },
  so2: {
    label: "SO₂",
    unit: "µg/m³",
    maxLbl: "380+ µg/m³",
    stops: [2, 40, 80, 200, 380, 800],
    aqiBps: [
      [0, 40, 0, 50],
      [40, 80, 51, 100],
      [80, 380, 101, 200],
      [380, 800, 201, 300],
      [800, 1600, 301, 400],
      [1600, 2100, 401, 500],
    ],
    priorKey: "so2_tpy",
  },
  o3: {
    label: "O₃",
    unit: "µg/m³",
    maxLbl: "208+ µg/m³",
    stops: [10, 50, 100, 168, 208, 400],
    aqiBps: [
      [0, 50, 0, 50],
      [50, 100, 51, 100],
      [100, 168, 101, 200],
      [168, 208, 201, 300],
      [208, 748, 301, 400],
      [748, 1000, 401, 500],
    ],
  },
  co: {
    label: "CO",
    unit: "mg/m³",
    maxLbl: "10+ mg/m³",
    stops: [0.2, 1.0, 2.0, 5.0, 10.0, 17.0],
    aqiBps: [
      [0, 1, 0, 50],
      [1, 2, 51, 100],
      [2, 10, 101, 200],
      [10, 17, 201, 300],
      [17, 34, 301, 400],
      [34, 46, 401, 500],
    ],
    priorKey: "co_tpy",
  },
};

function computePollutantSubIndex(pollutant: PollutantKey, val: number): number {
  const c = Math.max(0, val);
  for (const [cLo, cHi, iLo, iHi] of POLLUTANT_META[pollutant].aqiBps) {
    if (c <= cHi) return Math.round(((iHi - iLo) / Math.max(cHi - cLo, 1e-6)) * (c - cLo) + iLo);
  }
  return 500;
}

function stationPollutantVal(st: IndiaStation, pollutant: PollutantKey): number | null {
  if (pollutant === "pm2_5") return st.pm2_5_repaired ?? st.pm2_5 ?? null;
  if (pollutant === "o3") return st.ozone ?? null;
  return st[pollutant] ?? null;
}

function sampleIndiaPollutantRgba(pollutant: PollutantKey, val: number): [number, number, number, number] {
  const s = POLLUTANT_META[pollutant].stops;
  const stops: Array<[number, number, number, number, number]> = [
    [s[0], 22, 163, 74, 68],
    [s[1], 101, 163, 13, 88],
    [s[2], 234, 179, 8, 108],
    [s[3], 249, 115, 22, 128],
    [s[4], 239, 68, 68, 148],
    [s[5], 190, 18, 60, 165],
  ];
  const v = Math.max(s[0], Math.min(s[5], val));
  let lo = stops[0];
  let hi = stops[stops.length - 1];
  for (let i = 0; i < stops.length - 1; i++) {
    if (v >= stops[i][0] && v <= stops[i + 1][0]) {
      lo = stops[i];
      hi = stops[i + 1];
      break;
    }
  }
  const f = (v - lo[0]) / Math.max(hi[0] - lo[0], 1e-6);
  return [
    Math.round(lo[1] + (hi[1] - lo[1]) * f),
    Math.round(lo[2] + (hi[2] - lo[2]) * f),
    Math.round(lo[3] + (hi[3] - lo[3]) * f),
    Math.round(lo[4] + (hi[4] - lo[4]) * f),
  ];
}

function aqiColor(aqi: number | null): string {
  if (aqi == null) return "#64748b";
  if (aqi <= 50) return "#22c55e";
  if (aqi <= 100) return "#84cc16";
  if (aqi <= 200) return "#eab308";
  if (aqi <= 300) return "#f97316";
  if (aqi <= 400) return "#ef4444";
  return "#be123c";
}

function isPointInPlume(lat: number, lon: number, ring?: number[][]): boolean {
  if (!ring || ring.length < 3) return false;
  let inside = false;
  for (let i = 0, j = ring.length - 1; i < ring.length; j = i++) {
    const xi = ring[i][0];
    const yi = ring[i][1];
    const xj = ring[j][0];
    const yj = ring[j][1];
    if (yi > lat !== yj > lat && lon < ((xj - xi) * (lat - yi)) / (yj - yi + 1e-12) + xi) {
      inside = !inside;
    }
  }
  return inside;
}

function sampleThermalRgba(t: number): [number, number, number, number] {
  const c = Math.max(0, Math.min(1, t));
  if (c < 0.06) return [0, 0, 0, 0];
  const stops: Array<[number, number, number, number]> = [
    [0.06, 14, 116, 144],
    [0.30, 6, 182, 212],
    [0.54, 245, 158, 11],
    [0.78, 249, 115, 22],
    [1.0, 244, 63, 94],
  ];
  let lo = stops[0];
  let hi = stops[stops.length - 1];
  for (let i = 0; i < stops.length - 1; i++) {
    if (c >= stops[i][0] && c <= stops[i + 1][0]) {
      lo = stops[i];
      hi = stops[i + 1];
      break;
    }
  }
  const f = (c - lo[0]) / Math.max(hi[0] - lo[0], 1e-6);
  return [
    Math.round(lo[1] + (hi[1] - lo[1]) * f),
    Math.round(lo[2] + (hi[2] - lo[2]) * f),
    Math.round(lo[3] + (hi[3] - lo[3]) * f),
    Math.round(162 * Math.pow((c - 0.06) / 0.94, 0.78)),
  ];
}

const DEG_TO_RAD = Math.PI / 180;
const RAD_TO_DEG = 180 / Math.PI;

function mercY(lat: number): number {
  const clamped = Math.max(-85, Math.min(85, lat));
  return Math.log(Math.tan(Math.PI / 4 + (clamped * DEG_TO_RAD) / 2));
}

function invMercY(y: number): number {
  return (2 * Math.atan(Math.exp(y)) - Math.PI / 2) * RAD_TO_DEG;
}

/** Clip HTML5 Canvas to India MultiPolygon rings in exact Web Mercator (EPSG:3857) space. */
function clipCanvasToIndia(
  ctx: CanvasRenderingContext2D,
  minLon: number,
  maxLon: number,
  minLat: number,
  maxLat: number,
  w: number,
  h: number
): void {
  const geom = (indiaBoundaryData as { geometry: { type: string; coordinates: number[][][][] } })
    .geometry;
  const polys = geom.coordinates;
  const spanLon = maxLon - minLon;
  const yMin = mercY(minLat);
  const yMax = mercY(maxLat);
  const spanY = yMax - yMin;

  ctx.beginPath();
  for (const poly of polys) {
    for (const ring of poly) {
      ring.forEach(([lon, lat], idx) => {
        const px = ((lon - minLon) / spanLon) * w;
        const py = ((yMax - mercY(lat)) / spanY) * h;
        if (idx === 0) ctx.moveTo(px, py);
        else ctx.lineTo(px, py);
      });
      ctx.closePath();
    }
  }
  ctx.clip();
}

/** Build continuous India pollutant heatmap fused from live CPCB + CAMS points in EPSG:3857. */
function buildNationalHeatmapOverlay(
  stations: IndiaStation[],
  camsPoints: NonNullable<IndiaOverviewResponse["cams_points"]>,
  pollutant: PollutantKey,
  scaleFactor = 1.0
): { url: string; bounds: L.LatLngBoundsExpression } | null {
  const effScale = pollutant === "pm2_5" ? scaleFactor : 1.0;
  const stPairs: Array<[number, number, number]> = [];
  for (const s of stations) {
    const v = stationPollutantVal(s, pollutant);
    if (v != null && s.latitude >= 6 && s.latitude <= 38) {
      stPairs.push([s.latitude, s.longitude, Number(v)]);
    }
  }
  if (stPairs.length === 0 && camsPoints.length === 0) return null;

  const minLat = 6.5;
  const maxLat = 37.5;
  const minLon = 68.0;
  const maxLon = 97.5;
  const W = 340;
  const H = 340;
  const yMin = mercY(minLat);
  const yMax = mercY(maxLat);

  const rawCanvas = document.createElement("canvas");
  rawCanvas.width = W;
  rawCanvas.height = H;
  const rawCtx = rawCanvas.getContext("2d");
  if (!rawCtx) return null;
  const img = rawCtx.createImageData(W, H);
  const px = img.data;

  const camsVal = (c: (typeof camsPoints)[number]): number | null => {
    if (pollutant === "pm2_5") return c.pm2_5 + 0.18 * c.dust;
    if (pollutant === "pm10") return c.pm10 ?? c.pm2_5 * 1.9 + c.dust;
    if (pollutant === "no2") return c.no2 ?? null;
    if (pollutant === "so2") return c.so2 ?? null;
    if (pollutant === "o3") return c.o3 ?? null;
    if (pollutant === "co") return c.co ?? null;
    return null;
  };
  const fallbackVal = POLLUTANT_META[pollutant].stops[1] * 0.8;

  for (let py = 0; py < H; py++) {
    const lat = invMercY(yMax - ((py + 0.5) / H) * (yMax - yMin));
    for (let pxX = 0; pxX < W; pxX++) {
      const lon = minLon + ((pxX + 0.5) / W) * (maxLon - minLon);

      let wStSum = 0;
      let vStSum = 0;
      let maxStW = 0;
      for (let i = 0; i < stPairs.length; i++) {
        const dLat = lat - stPairs[i][0];
        const dLon = (lon - stPairs[i][1]) * 0.9;
        const d2 = dLat * dLat + dLon * dLon;
        if (d2 > 14.0) continue;
        const w = 1.0 / (d2 + 0.18);
        wStSum += w;
        vStSum += w * stPairs[i][2];
        if (w > maxStW) maxStW = w;
      }

      let wAqSum = 0;
      let vAqSum = 0;
      for (let i = 0; i < camsPoints.length; i++) {
        const c = camsPoints[i];
        const cv = camsVal(c);
        if (cv == null) continue;
        const dLat = lat - c.lat;
        const dLon = (lon - c.lon) * 0.9;
        const d2 = dLat * dLat + dLon * dLon;
        const w = 1.0 / (d2 + 2.8);
        wAqSum += w;
        vAqSum += w * cv;
      }

      const stEst = wStSum > 0 ? vStSum / wStSum : fallbackVal;
      const aqEst = wAqSum > 0 ? vAqSum / wAqSum : stEst;
      const hasAnyCams = wAqSum > 0;
      const stTrust = hasAnyCams ? Math.min(0.82, maxStW / (maxStW + 1.4)) : 1.0;
      const fused = (stTrust * stEst + (1 - stTrust) * aqEst) * effScale;

      const [r, g, b, a] = sampleIndiaPollutantRgba(pollutant, fused);
      const idx = (py * W + pxX) * 4;
      px[idx] = r;
      px[idx + 1] = g;
      px[idx + 2] = b;
      px[idx + 3] = a;
    }
  }
  rawCtx.putImageData(img, 0, 0);

  const outCanvas = document.createElement("canvas");
  outCanvas.width = W;
  outCanvas.height = H;
  const outCtx = outCanvas.getContext("2d");
  if (!outCtx) return null;
  outCtx.save();
  clipCanvasToIndia(outCtx, minLon, maxLon, minLat, maxLat, W, H);
  outCtx.drawImage(rawCanvas, 0, 0);
  outCtx.restore();

  return {
    url: outCanvas.toDataURL("image/png"),
    bounds: [
      [minLat, minLon],
      [maxLat, maxLon],
    ],
  };
}

/** High-resolution 0.01 deg Gaussian-smoothed RGBA overlay for primary inventory species. */
function buildSmoothedCityHeatmap(
  cells: HealthResponse["grid_heatmap"],
  pollutant: PollutantKey
): { url: string; bounds: L.LatLngBoundsExpression; maxTpy: number } | null {
  const priorKey = POLLUTANT_META[pollutant].priorKey;
  if (cells.length === 0 || !priorKey) return null;
  const latSet = Array.from(new Set(cells.map((c) => Number(c.midlat.toFixed(4))))).sort(
    (a, b) => a - b
  );
  const lonSet = Array.from(new Set(cells.map((c) => Number(c.midlong.toFixed(4))))).sort(
    (a, b) => a - b
  );
  const ny = latSet.length;
  const nx = lonSet.length;
  if (ny < 2 || nx < 2) return null;

  const latIdx = new Map(latSet.map((v, i) => [v, i]));
  const lonIdx = new Map(lonSet.map((v, i) => [v, i]));
  const rawGrid = new Float32Array(ny * nx);
  let maxLog = 1e-6;
  let maxTpy = 0;

  for (const c of cells) {
    const iy = latIdx.get(Number(c.midlat.toFixed(4)));
    const ix = lonIdx.get(Number(c.midlong.toFixed(4)));
    if (iy == null || ix == null) continue;
    const tpy = Math.max(0, Number(c[priorKey] ?? c.pm2_5_tpy ?? 0));
    if (tpy > maxTpy) maxTpy = tpy;
    const lv = Math.log1p(tpy);
    rawGrid[iy * nx + ix] = lv;
    if (lv > maxLog) maxLog = lv;
  }

  let grid = rawGrid;
  for (let pass = 0; pass < 2; pass++) {
    const next = new Float32Array(ny * nx);
    for (let y = 0; y < ny; y++) {
      for (let x = 0; x < nx; x++) {
        let sum = 0;
        let wsum = 0;
        for (let dy = -1; dy <= 1; dy++) {
          const yy = y + dy;
          if (yy < 0 || yy >= ny) continue;
          const wy = dy === 0 ? 2 : 1;
          for (let dx = -1; dx <= 1; dx++) {
            const xx = x + dx;
            if (xx < 0 || xx >= nx) continue;
            const w = wy * (dx === 0 ? 2 : 1);
            sum += grid[yy * nx + xx] * w;
            wsum += w;
          }
        }
        next[y * nx + x] = sum / wsum;
      }
    }
    grid = next;
  }

  const outW = 360;
  const outH = 360;
  const canvas = document.createElement("canvas");
  canvas.width = outW;
  canvas.height = outH;
  const ctx = canvas.getContext("2d");
  if (!ctx) return null;

  const imgData = ctx.createImageData(outW, outH);
  const px = imgData.data;
  const scaleNorm = Math.max(maxLog * 0.88, 1e-6);

  const edgeFade = (u: number): number => {
    const m = 0.09;
    const d = Math.min(u, 1 - u);
    if (d >= m) return 1;
    return 0.5 - 0.5 * Math.cos((Math.PI * Math.max(0, d)) / m);
  };

  const dLat = (latSet[ny - 1] - latSet[0]) / (ny - 1);
  const dLon = (lonSet[nx - 1] - lonSet[0]) / (nx - 1);
  const minLatEdge = latSet[0] - dLat * 0.5;
  const maxLatEdge = latSet[ny - 1] + dLat * 0.5;
  const minLonEdge = lonSet[0] - dLon * 0.5;
  const maxLonEdge = lonSet[nx - 1] + dLon * 0.5;
  const yMinEdge = mercY(minLatEdge);
  const yMaxEdge = mercY(maxLatEdge);
  const latSpanGrid = Math.max(latSet[ny - 1] - latSet[0], 1e-6);
  const lonSpanGrid = Math.max(lonSet[nx - 1] - lonSet[0], 1e-6);

  for (let py = 0; py < outH; py++) {
    const vyFade = edgeFade((py + 0.5) / outH);
    const curLat = invMercY(yMaxEdge - ((py + 0.5) / outH) * (yMaxEdge - yMinEdge));
    const gy = Math.max(0, Math.min(ny - 1, ((curLat - latSet[0]) / latSpanGrid) * (ny - 1)));
    const y0 = Math.floor(gy);
    const y1 = Math.min(ny - 1, y0 + 1);
    const fy = gy - y0;

    for (let pxX = 0; pxX < outW; pxX++) {
      const curLon = minLonEdge + ((pxX + 0.5) / outW) * (maxLonEdge - minLonEdge);
      const gx = Math.max(0, Math.min(nx - 1, ((curLon - lonSet[0]) / lonSpanGrid) * (nx - 1)));
      const x0 = Math.floor(gx);
      const x1 = Math.min(nx - 1, x0 + 1);
      const fx = gx - x0;

      const interp =
        grid[y0 * nx + x0] * (1 - fx) * (1 - fy) +
        grid[y0 * nx + x1] * fx * (1 - fy) +
        grid[y1 * nx + x0] * (1 - fx) * fy +
        grid[y1 * nx + x1] * fx * fy;

      const [r, g, b, a] = sampleThermalRgba(interp / scaleNorm);
      const fade = vyFade * edgeFade((pxX + 0.5) / outW);
      const idx = (py * outW + pxX) * 4;
      px[idx] = r;
      px[idx + 1] = g;
      px[idx + 2] = b;
      px[idx + 3] = Math.round(a * fade);
    }
  }
  ctx.putImageData(imgData, 0, 0);

  return {
    url: canvas.toDataURL("image/png"),
    bounds: [
      [minLatEdge, minLonEdge],
      [maxLatEdge, maxLonEdge],
    ],
    maxTpy,
  };
}

/** Bilinear lookup inside 6x6 Open-Meteo India wind grid, falling back to local query wind. */
function sampleWindAtLatLon(
  lat: number,
  lon: number,
  windGrid?: { lats?: number[]; lons?: number[]; u?: number[]; v?: number[] },
  fallbackU = 1.6,
  fallbackV = -0.8
): [number, number] {
  const lats = windGrid?.lats;
  const lons = windGrid?.lons;
  const uArr = windGrid?.u;
  const vArr = windGrid?.v;
  if (!lats?.length || !lons?.length || !uArr?.length || !vArr?.length) {
    return [fallbackU, fallbackV];
  }
  const ny = lats.length;
  const nx = lons.length;
  const fy = Math.max(0, Math.min(ny - 1, ((lat - lats[0]) / (lats[ny - 1] - lats[0])) * (ny - 1)));
  const fx = Math.max(0, Math.min(nx - 1, ((lon - lons[0]) / (lons[nx - 1] - lons[0])) * (nx - 1)));
  const y0 = Math.floor(fy);
  const y1 = Math.min(ny - 1, y0 + 1);
  const x0 = Math.floor(fx);
  const x1 = Math.min(nx - 1, x0 + 1);
  const dy = fy - y0;
  const dx = fx - x0;

  const interp = (arr: number[]) =>
    arr[y0 * nx + x0] * (1 - dx) * (1 - dy) +
    arr[y0 * nx + x1] * dx * (1 - dy) +
    arr[y1 * nx + x0] * (1 - dx) * dy +
    arr[y1 * nx + x1] * dx * dy;

  return [interp(uArr), interp(vArr)];
}

export function AirshedMap({
  health,
  indiaOverview,
  attribution,
  selectedLat,
  selectedLon,
  hoursAgo,
  pollutant,
  scenarioDeltaPct = 0,
  flyTarget,
  onSelectCoordinate,
  onChangeHoursAgo,
  onChangePollutant,
}: AirshedMapProps) {
  const containerRef = useRef<HTMLDivElement | null>(null);
  const windCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const mapRef = useRef<L.Map | null>(null);
  const canvasRendererRef = useRef<L.Canvas | null>(null);
  const borderLayerRef = useRef<L.LayerGroup | null>(null);
  const nationalHeatRef = useRef<L.LayerGroup | null>(null);
  const cityHeatRef = useRef<L.LayerGroup | null>(null);
  const markerLayerRef = useRef<L.LayerGroup | null>(null);
  const dynamicLayerRef = useRef<L.LayerGroup | null>(null);

  const [mapZoom, setMapZoom] = useState<number>(5);
  const [isPlaying, setIsPlaying] = useState<boolean>(false);
  const [cityHeatMode, setCityHeatMode] = useState<"prior" | "ambient">("prior");
  const lastMarkerClickMsRef = useRef<number>(0);
  const [layers, setLayers] = useState({
    heatmap: true,
    wind: true,
    cone: true,
    stations: true,
    factories: true,
    fires: true,
  });

  const onSelectCoordRef = useRef(onSelectCoordinate);
  onSelectCoordRef.current = onSelectCoordinate;
  const windGridRef = useRef(indiaOverview?.wind_grid);
  windGridRef.current = indiaOverview?.wind_grid;
  const attrWindRef = useRef<{ u: number; v: number }>({
    u: attribution?.u_wind ?? 1.5,
    v: attribution?.v_wind ?? -0.8,
  });
  attrWindRef.current = { u: attribution?.u_wind ?? 1.5, v: attribution?.v_wind ?? -0.8 };
  const zoomRef = useRef(mapZoom);
  zoomRef.current = mapZoom;

  // Timeline playback loop (-24h -> Live 0h)
  useEffect(() => {
    if (!isPlaying) return;
    const id = window.setInterval(() => {
      onChangeHoursAgo(hoursAgo <= 0 ? 24 : hoursAgo - 2);
    }, 1150);
    return () => window.clearInterval(id);
  }, [isPlaying, hoursAgo, onChangeHoursAgo]);

  const scenarioScale = useMemo(
    () => (Math.abs(scenarioDeltaPct) >= 0.5 ? Math.max(0.15, 1 + scenarioDeltaPct / 100) : 1.0),
    [scenarioDeltaPct]
  );

  const nationalHeatmap = useMemo(() => {
    if (!indiaOverview) return null;
    return buildNationalHeatmapOverlay(
      indiaOverview.stations,
      indiaOverview.cams_points ?? [],
      pollutant,
      scenarioScale
    );
  }, [indiaOverview, pollutant, scenarioScale]);

  const cityHeatmap = useMemo(
    () => (health ? buildSmoothedCityHeatmap(health.grid_heatmap, pollutant) : null),
    [health, pollutant]
  );

  // Switch cleanly to ambient concentration field when exploring non-PM2.5 gaseous pollutants
  useEffect(() => {
    if (pollutant === "pm2_5") setCityHeatMode("prior");
    else setCityHeatMode("ambient");
  }, [pollutant]);

  const outerPlumeRing = useMemo(() => {
    const geom = attribution?.upwind_plume_geojson?.geometry as
      | { coordinates?: number[][][] }
      | undefined;
    return geom?.coordinates?.[0];
  }, [attribution]);

  const upwindCounts = useMemo(() => {
    const culprits = attribution?.upwind_culprits ?? [];
    const factories = culprits.filter((c) => c.kind === "factory" && c.inside_plume).length;
    const fires = culprits.filter((c) => c.kind === "fire" && c.inside_plume).length;
    return { factories, fires };
  }, [attribution]);

  // Initialize ONE unified India Leaflet map
  useEffect(() => {
    if (!containerRef.current || mapRef.current) return;

    const renderer = L.canvas({ padding: 0.5, tolerance: 10 });
    canvasRendererRef.current = renderer;

    const map = L.map(containerRef.current, {
      center: [21.8, 79.0],
      zoom: 5,
      minZoom: 4,
      maxBounds: [
        [-2.0, 56.0],
        [43.0, 108.0],
      ],
      maxBoundsViscosity: 0.75,
      zoomControl: true,
      preferCanvas: true,
    });

    L.tileLayer("https://tile.openstreetmap.org/{z}/{x}/{y}.png", {
      attribution: "&copy; OpenStreetMap · CPCB · Open-Meteo CAMS · Climate TRACE · FIRMS",
      maxZoom: 18,
      className: "dark-osm-tiles",
    }).addTo(map);

    nationalHeatRef.current = L.layerGroup().addTo(map);
    cityHeatRef.current = L.layerGroup().addTo(map);
    borderLayerRef.current = L.layerGroup().addTo(map);
    dynamicLayerRef.current = L.layerGroup().addTo(map);
    markerLayerRef.current = L.layerGroup().addTo(map);

    L.geoJSON(indiaBoundaryData as GeoJSON.GeoJsonObject, {
      style: {
        color: "rgba(56, 189, 248, 0.35)",
        weight: 1.2,
        fill: false,
      },
      interactive: false,
    }).addTo(borderLayerRef.current);

    map.on("zoomend", () => setMapZoom(map.getZoom()));
    map.on("click", (ev: L.LeafletMouseEvent) => {
      if (performance.now() - lastMarkerClickMsRef.current < 160) return;
      onSelectCoordRef.current(ev.latlng.lat, ev.latlng.lng, false);
    });

    mapRef.current = map;
    return () => {
      map.remove();
      mapRef.current = null;
    };
  }, []);

  // Fly smoothly whenever search / city quick-pill updates target
  useEffect(() => {
    const map = mapRef.current;
    if (!map || !flyTarget) return;
    map.flyTo([flyTarget.lat, flyTarget.lon], flyTarget.zoom, { duration: 0.85 });
  }, [flyTarget]);

  // Lightweight animated wind particle streamline overlay synced cleanly with Leaflet viewport
  useEffect(() => {
    const canvas = windCanvasRef.current;
    const map = mapRef.current;
    if (!canvas || !map) return;
    const ctx = canvas.getContext("2d");
    if (!ctx) return;

    if (!layers.wind) {
      ctx.clearRect(0, 0, canvas.width, canvas.height);
      return;
    }

    const particles = Array.from({ length: 120 }, () => ({
      x: Math.random() * 800,
      y: Math.random() * 600,
      age: Math.floor(Math.random() * 55),
    }));

    const syncSize = () => {
      const sz = map.getSize();
      if (canvas.width !== sz.x || canvas.height !== sz.y) {
        canvas.width = sz.x;
        canvas.height = sz.y;
      }
    };
    const resetParticles = () => {
      syncSize();
      ctx.clearRect(0, 0, canvas.width, canvas.height);
      for (const p of particles) {
        p.x = Math.random() * canvas.width;
        p.y = Math.random() * canvas.height;
        p.age = Math.floor(Math.random() * 45);
      }
    };

    syncSize();
    map.on("move", resetParticles);
    map.on("resize", resetParticles);

    let rafId = 0;
    const step = () => {
      if (canvas.width > 0 && canvas.height > 0) {
        ctx.fillStyle = "rgba(8, 12, 22, 0.08)";
        ctx.globalCompositeOperation = "destination-out";
        ctx.fillRect(0, 0, canvas.width, canvas.height);
        ctx.globalCompositeOperation = "source-over";
        ctx.strokeStyle = "rgba(165, 243, 252, 0.42)";
        ctx.lineWidth = 1.15;

        const wg = windGridRef.current;
        const locW = attrWindRef.current;
        const isLocalZoom = zoomRef.current >= 9;

        for (const p of particles) {
          if (p.age > 55 || p.x < 0 || p.x > canvas.width || p.y < 0 || p.y > canvas.height) {
            p.x = Math.random() * canvas.width;
            p.y = Math.random() * canvas.height;
            p.age = 0;
          }
          const ll = map.containerPointToLatLng([p.x, p.y]);
          const [gu, gv] = sampleWindAtLatLon(ll.lat, ll.lng, wg, locW.u, locW.v);
          // Smooth local wind dominance when zoomed into an urban airshed
          const u = isLocalZoom ? 0.65 * locW.u + 0.35 * gu : gu;
          const v = isLocalZoom ? 0.65 * locW.v + 0.35 * gv : gv;
          const speedScale = isLocalZoom ? 0.55 : 0.38;
          const nx = p.x + u * speedScale;
          const ny = p.y - v * speedScale;

          ctx.beginPath();
          ctx.moveTo(p.x, p.y);
          ctx.lineTo(nx, ny);
          ctx.stroke();

          p.x = nx;
          p.y = ny;
          p.age += 1;
        }
      }
      rafId = window.requestAnimationFrame(step);
    };
    rafId = window.requestAnimationFrame(step);

    return () => {
      window.cancelAnimationFrame(rafId);
      map.off("move", resetParticles);
      map.off("resize", resetParticles);
    };
  }, [layers.wind]);

  const isCityPriorActive =
    layers.heatmap &&
    cityHeatMode === "prior" &&
    mapZoom >= 9 &&
    attribution?.resolution_tier === "airshed_0.01deg" &&
    cityHeatmap != null;

  // Continuous All-India Heatmap (always active; acts as smooth ambient backdrop outside 0.01 deg grid)
  useEffect(() => {
    const group = nationalHeatRef.current;
    if (!group) return;
    group.clearLayers();
    if (!layers.heatmap || !nationalHeatmap) return;
    const natOpacity = isCityPriorActive ? (mapZoom >= 10 ? 0.42 : 0.52) : 0.85;
    L.imageOverlay(nationalHeatmap.url, nationalHeatmap.bounds, {
      opacity: natOpacity,
      interactive: false,
    }).addTo(group);
  }, [layers.heatmap, nationalHeatmap, isCityPriorActive, mapZoom]);

  // High-resolution 0.01 deg city emission heatmap smoothly overlays at zoom >= 9 when selected
  useEffect(() => {
    const group = cityHeatRef.current;
    if (!group) return;
    group.clearLayers();
    if (!isCityPriorActive || !cityHeatmap) return;
    L.imageOverlay(cityHeatmap.url, cityHeatmap.bounds, {
      opacity: 0.86,
      interactive: false,
    }).addTo(group);
  }, [isCityPriorActive, cityHeatmap]);

  // Seamless marker layer across zoom levels (India-wide + high-res metro overlay)
  useEffect(() => {
    const group = markerLayerRef.current;
    const renderer = canvasRendererRef.current;
    if (!group || !renderer) return;
    group.clearLayers();

    const popupOpts: L.PopupOptions = {
      autoPanPaddingTopLeft: L.point(56, 20),
      autoPanPaddingBottomRight: L.point(24, 48),
      maxWidth: 320,
    };
    const stopMarkerProp = (ev: L.LeafletMouseEvent) => {
      lastMarkerClickMsRef.current = performance.now();
      L.DomEvent.stopPropagation(ev);
    };

    const insideTrainedMetro =
      mapZoom >= 9 && attribution?.resolution_tier === "airshed_0.01deg" && health != null;

    if (insideTrainedMetro && health) {
      if (layers.factories) {
        for (const pt of health.point_sources) {
          const inside = isPointInPlume(pt.latitude, pt.longitude, outerPlumeRing);
          const baseR = Math.min(8.5, 4 + Math.log10(Math.max(pt.emissions_tpy, 10)));
          L.circleMarker([pt.latitude, pt.longitude], {
            renderer,
            radius: inside ? baseR + 1.6 : baseR,
            color: inside ? "#fef08a" : "#f59e0b",
            fillColor: inside ? "#f59e0b" : "#fbbf24",
            fillOpacity: outerPlumeRing ? (inside ? 0.96 : 0.42) : 0.78,
            weight: inside ? 2.2 : 1.2,
          })
            .on("click", stopMarkerProp)
            .bindPopup(
              `<strong>${pt.name}</strong>${inside ? ` <span style="color:#38bdf8">[Upwind]</span>` : ""}` +
                `<br/>${pt.sector} · ${pt.emissions_tpy.toFixed(1)} t/yr PM2.5`,
              popupOpts
            )
            .addTo(group);
        }
      }

      if (layers.fires) {
        for (const fire of health.firms_fires) {
          const inside = isPointInPlume(fire.latitude, fire.longitude, outerPlumeRing);
          L.circleMarker([fire.latitude, fire.longitude], {
            renderer,
            radius: inside ? 5.2 : 3.6,
            color: inside ? "#fecdd3" : "#ef4444",
            fillColor: "#f43f5e",
            fillOpacity: outerPlumeRing ? (inside ? 0.95 : 0.45) : 0.85,
            weight: inside ? 1.8 : 1,
          })
            .on("click", stopMarkerProp)
            .bindPopup(`NASA FIRMS Fire · FRP ${fire.frp} MW · ${fire.acq_date}`, popupOpts)
            .addTo(group);
        }
      }

      if (layers.stations) {
        const formatCoPollutants = (stRec: {
          pm10?: number | null;
          no2?: number | null;
          so2?: number | null;
          ozone?: number | null;
          co?: number | null;
          nh3?: number | null;
        }): string => {
          const parts: string[] = [];
          if (stRec.pm10 != null) parts.push(`PM10 ${stRec.pm10.toFixed(0)}`);
          if (stRec.no2 != null) parts.push(`NO₂ ${stRec.no2.toFixed(1)}`);
          if (stRec.so2 != null) parts.push(`SO₂ ${stRec.so2.toFixed(1)}`);
          if (stRec.ozone != null) parts.push(`O₃ ${stRec.ozone.toFixed(1)}`);
          if (stRec.co != null) parts.push(`CO ${stRec.co.toFixed(2)}`);
          if (stRec.nh3 != null) parts.push(`NH₃ ${stRec.nh3.toFixed(1)}`);
          return parts.length > 0 ? `<br/><span style="opacity:0.85">${parts.join(" · ")}</span>` : "";
        };

        for (const st of health.stations) {
          const isRepaired = st.status === "repaired";
          L.circleMarker([st.latitude, st.longitude], {
            renderer,
            radius: 5.5,
            color: isRepaired ? "#fbbf24" : "#ffffff",
            fillColor: isRepaired ? "#f59e0b" : "#38bdf8",
            fillOpacity: 0.96,
            weight: isRepaired ? 2.4 : 1.8,
          })
            .on("click", stopMarkerProp)
            .bindPopup(
              `<strong>${st.station_id}</strong>${isRepaired ? " (Auto-Repaired)" : ""}` +
                `<br/>PM2.5: <b>${st.pm2_5_cleaned.toFixed(1)} µg/m³</b>` +
                formatCoPollutants(st),
              popupOpts
            )
            .addTo(group);
        }
      }
      return;
    }

    if (!indiaOverview) return;

    if (layers.factories) {
      for (const pt of indiaOverview.point_sources) {
        const inside = isPointInPlume(pt.latitude, pt.longitude, outerPlumeRing);
        L.circleMarker([pt.latitude, pt.longitude], {
          renderer,
          radius: inside ? 5.5 : 3.2,
          color: inside ? "#fef08a" : "#f59e0b",
          fillColor: "#fbbf24",
          fillOpacity: inside ? 0.95 : 0.52,
          weight: inside ? 2 : 1,
        })
          .on("click", stopMarkerProp)
          .bindPopup(
            `<strong>${pt.name}</strong>${inside ? ` <span style="color:#38bdf8">[Upwind]</span>` : ""}` +
              `<br/>Climate TRACE: ${pt.sector} · ${pt.emissions_tpy.toFixed(0)} t/yr`,
            popupOpts
          )
          .addTo(group);
      }
    }

    if (layers.fires) {
      for (const fire of indiaOverview.firms_fires) {
        const inside = isPointInPlume(fire.latitude, fire.longitude, outerPlumeRing);
        L.circleMarker([fire.latitude, fire.longitude], {
          renderer,
          radius: inside ? 4.8 : 2.8,
          color: inside ? "#fecdd3" : "#f43f5e",
          fillColor: "#f43f5e",
          fillOpacity: inside ? 0.95 : 0.65,
          weight: 1,
        })
          .on("click", stopMarkerProp)
          .bindPopup(`NASA FIRMS Fire · FRP ${fire.frp.toFixed(1)} MW · ${fire.acq_date}`, popupOpts)
          .addTo(group);
      }
    }

    if (layers.stations) {
      const ordered = [...indiaOverview.stations].sort((a, b) => (a.aqi ?? -1) - (b.aqi ?? -1));
      const pMeta = POLLUTANT_META[pollutant];
      for (const st of ordered) {
        const isRepaired = st.status === "repaired";
        const basePm = st.pm2_5_repaired ?? st.pm2_5;
        const scaledPm = basePm != null ? basePm * scenarioScale : null;
        const rawPol = stationPollutantVal(st, pollutant);
        const effPol = rawPol != null ? (pollutant === "pm2_5" ? rawPol * scenarioScale : rawPol) : null;
        const effSub =
          effPol != null
            ? pollutant === "pm2_5" && scenarioScale === 1.0 && st.aqi != null
              ? st.aqi
              : computePollutantSubIndex(pollutant, effPol)
            : null;
        const col = aqiColor(effSub);
        const coParts: string[] = [];
        if (st.pm10 != null) coParts.push(`PM10 ${st.pm10.toFixed(0)}`);
        if (st.no2 != null) coParts.push(`NO₂ ${st.no2.toFixed(1)}`);
        if (st.so2 != null) coParts.push(`SO₂ ${st.so2.toFixed(1)}`);
        if (st.ozone != null) coParts.push(`O₃ ${st.ozone.toFixed(1)}`);
        if (st.co != null) coParts.push(`CO ${st.co.toFixed(2)}`);
        if (st.nh3 != null) coParts.push(`NH₃ ${st.nh3.toFixed(1)}`);
        const coLine =
          coParts.length > 0 ? `<br/><span style="opacity:0.85">${coParts.join(" · ")}</span>` : "";
        const focalLine =
          pollutant === "pm2_5"
            ? `PM2.5: <b>${scaledPm != null ? scaledPm.toFixed(1) : "N/A"} µg/m³</b>${effSub != null ? ` · AQI ${effSub}` : ""}`
            : `${pMeta.label}: <b>${effPol != null ? effPol.toFixed(pollutant === "co" ? 2 : 1) : "N/A"} ${pMeta.unit}</b>` +
              `${effSub != null ? ` (Sub-Idx ${effSub})` : ""} · PM2.5 ${scaledPm != null ? scaledPm.toFixed(1) : "N/A"} µg/m³`;
        L.circleMarker([st.latitude, st.longitude], {
          renderer,
          radius: mapZoom >= 8 ? 5.4 : 4.2,
          color: isRepaired ? "#fbbf24" : "#080c16",
          fillColor: col,
          fillOpacity: 0.92,
          weight: isRepaired ? 2.1 : 1.0,
        })
          .on("click", stopMarkerProp)
          .bindPopup(
            `<strong>${st.station_name ?? st.station_id ?? "CPCB Station"}</strong>` +
              `${isRepaired ? " <span style='color:#fbbf24'>[Auto-Repaired]</span>" : ""}<br/>` +
              `${st.city}${st.state ? `, ${st.state}` : ""}<br/>` +
              focalLine +
              coLine,
            popupOpts
          )
          .addTo(group);
      }
    }

    // Show clickable 0.01 deg prebuilt airshed rings when zoomed out
    if (mapZoom < 9) {
      for (const hub of indiaOverview.cities) {
        if (!hub.trained) continue;
        L.circleMarker([hub.center_lat, hub.center_lon], {
          renderer,
          radius: 11,
          color: "#38bdf8",
          fillColor: "#38bdf8",
          fillOpacity: 0.18,
          weight: 1.8,
        })
          .bindTooltip(`${hub.city} · 0.01° High-Res Airshed (Click to zoom)`, {
            direction: "top",
            offset: [0, -8],
          })
          .on("click", (ev: L.LeafletMouseEvent) => {
            stopMarkerProp(ev);
            onSelectCoordRef.current(hub.center_lat, hub.center_lon, true);
          })
          .addTo(group);
      }
    }
  }, [
    indiaOverview,
    health,
    attribution?.resolution_tier,
    mapZoom,
    pollutant,
    outerPlumeRing,
    scenarioScale,
    layers.factories,
    layers.fires,
    layers.stations,
  ]);

  // Curved / Gaussian 3-shell dynamic plume cone & glowing clicked receptor
  useEffect(() => {
    const group = dynamicLayerRef.current;
    if (!group) return;
    group.clearLayers();

    if (layers.cone && attribution?.upwind_plume_geojson) {
      const props = (attribution.upwind_plume_geojson.properties ?? {}) as PlumeProperties;
      const toLatLngs = (ring: number[][]): L.LatLngExpression[] =>
        ring.map(([lon, lat]) => [lat, lon] as [number, number]);

      if (outerPlumeRing) {
        L.polygon(toLatLngs(outerPlumeRing), {
          color: "#38bdf8",
          weight: 1.4,
          opacity: 0.78,
          dashArray: "5 5",
          fillColor: "#0284c7",
          fillOpacity: 0.1,
          interactive: false,
        }).addTo(group);
      }
      if (props.shells?.mid) {
        L.polygon(toLatLngs(props.shells.mid), {
          stroke: false,
          fillColor: "#38bdf8",
          fillOpacity: 0.15,
          interactive: false,
        }).addTo(group);
      }
      if (props.shells?.core) {
        L.polygon(toLatLngs(props.shells.core), {
          stroke: false,
          fillColor: "#67e8f9",
          fillOpacity: 0.2,
          interactive: false,
        }).addTo(group);
      }

      const linePts = props.centerline ?? [
        [selectedLat - attribution.v_wind * 0.03, selectedLon - attribution.u_wind * 0.03],
        [selectedLat, selectedLon],
      ];
      L.polyline(linePts, {
        color: "#67e8f9",
        weight: 2.3,
        opacity: 0.92,
        className: "plume-flow-line",
        interactive: false,
      }).addTo(group);

      if (linePts.length >= 2) {
        const tail = linePts[linePts.length - 2];
        const head = linePts[linePts.length - 1];
        const ang = Math.atan2(head[0] - tail[0], head[1] - tail[1]);
        const headLen = mapZoom < 7 ? 0.08 : 0.011;
        L.polyline(
          [
            [head[0] - headLen * Math.sin(ang - 0.52), head[1] - headLen * Math.cos(ang - 0.52)],
            head,
            [head[0] - headLen * Math.sin(ang + 0.52), head[1] - headLen * Math.cos(ang + 0.52)],
          ],
          {
            color: "#cffafe",
            weight: 2.3,
            opacity: 0.95,
            interactive: false,
          }
        ).addTo(group);
      }
    }

    L.circleMarker([selectedLat, selectedLon], {
      radius: 13,
      stroke: false,
      fillColor: "#22c55e",
      fillOpacity: 0.26,
      interactive: false,
    }).addTo(group);

    L.circleMarker([selectedLat, selectedLon], {
      radius: 7,
      color: "#ffffff",
      fillColor: "#22c55e",
      fillOpacity: 0.98,
      weight: 2.2,
    })
      .on("click", (ev: L.LeafletMouseEvent) => {
        lastMarkerClickMsRef.current = performance.now();
        L.DomEvent.stopPropagation(ev);
      })
      .bindTooltip(
        attribution
          ? `${attribution.city}: ${attribution.total_pm25_ug.toFixed(1)} µg/m³ · AQI ${attribution.aqi}`
          : "Selected receptor",
        { permanent: false, direction: "top", offset: [0, -10], className: "receptor-tooltip" }
      )
      .addTo(group);
  }, [layers.cone, attribution, outerPlumeRing, selectedLat, selectedLon, mapZoom]);

  const toggleLayer = (key: keyof typeof layers) =>
    setLayers((prev) => ({ ...prev, [key]: !prev[key] }));

  const plumeProps = (attribution?.upwind_plume_geojson?.properties ?? {}) as PlumeProperties;
  const pMeta = POLLUTANT_META[pollutant];
  const isTrainedZoom = attribution?.resolution_tier === "airshed_0.01deg" && mapZoom >= 9;
  const hasPriorLayer = Boolean(pMeta.priorKey && cityHeatmap);
  const isCityPriorGlow = isTrainedZoom && cityHeatMode === "prior" && layers.heatmap && hasPriorLayer;

  return (
    <div className="card map-card">
      <div className="card-header map-header">
        <div className="map-title-group">
          <h2>
            {mapZoom >= 8 && attribution
              ? `${attribution.city}${attribution.resolution_tier === "airshed_0.01deg" ? " 0.01°" : ""} Airshed`
              : "All-India Air Quality"}
          </h2>
          {isTrainedZoom && layers.heatmap && hasPriorLayer && (
            <button
              type="button"
              className="tier-pill-sm tier-pill-toggle"
              onClick={() => setCityHeatMode((m) => (m === "prior" ? "ambient" : "prior"))}
              title="Click to switch between 0.01° emission prior (t/yr) and live ambient heatmap"
            >
              {cityHeatMode === "prior" ? "0.01° Prior" : `Live ${pMeta.label}`}
            </button>
          )}
        </div>
        <div className="layer-toggles">
          <button
            type="button"
            className={`chip-toggle ${layers.heatmap ? "active" : ""}`}
            onClick={() => toggleLayer("heatmap")}
          >
            Heatmap
          </button>
          <button
            type="button"
            className={`chip-toggle ${layers.wind ? "active" : ""}`}
            onClick={() => toggleLayer("wind")}
          >
            Wind Flow
          </button>
          <button
            type="button"
            className={`chip-toggle ${layers.cone ? "active" : ""}`}
            onClick={() => toggleLayer("cone")}
          >
            Plume Cone
          </button>
          <button
            type="button"
            className={`chip-toggle ${layers.stations ? "active" : ""}`}
            onClick={() => toggleLayer("stations")}
          >
            Stations
          </button>
          <button
            type="button"
            className={`chip-toggle ${layers.factories ? "active" : ""}`}
            onClick={() => toggleLayer("factories")}
          >
            Factories
          </button>
          <button
            type="button"
            className={`chip-toggle ${layers.fires ? "active" : ""}`}
            onClick={() => toggleLayer("fires")}
          >
            Fires
          </button>
        </div>
      </div>

      <div className="pollutant-strip">
        <span className="pollutant-lbl">Map Layer:</span>
        {(["pm2_5", "pm10", "no2", "so2", "o3", "co"] as PollutantKey[]).map((pk) => (
          <button
            key={pk}
            type="button"
            className={`chip-toggle ${pollutant === pk ? "active" : ""}`}
            onClick={() => onChangePollutant(pk)}
          >
            {POLLUTANT_META[pk].label}
          </button>
        ))}
      </div>

      <div className="map-stage">
        <div ref={containerRef} className="map-container" />
        <canvas ref={windCanvasRef} className="wind-canvas" />
        {attribution && (
          <div className="map-hud-pill">
            <span>
              <strong>{attribution.city}</strong> · {attribution.total_pm25_ug.toFixed(1)} µg/m³
              (AQI {attribution.aqi})
            </span>
            <span>
              · {selectedLat.toFixed(3)}°N, {selectedLon.toFixed(3)}°E
            </span>
            {plumeProps.fetch_km != null && (
              <span>
                · {plumeProps.curved ? "Curved" : "Smooth"} Fetch {plumeProps.fetch_km.toFixed(0)} km
              </span>
            )}
            {(upwindCounts.factories > 0 || upwindCounts.fires > 0) && (
              <span className="hud-highlight">
                · Upwind: {upwindCounts.factories} plants, {upwindCounts.fires} fires
              </span>
            )}
            {Math.abs(scenarioDeltaPct) >= 0.5 && (
              <span className="hud-scenario">
                · Scenario {scenarioDeltaPct > 0 ? "+" : ""}
                {scenarioDeltaPct.toFixed(1)}%
              </span>
            )}
          </div>
        )}
      </div>

      <div className="timeline-bar">
        <button
          type="button"
          className={`btn-xs ${isPlaying ? "btn-primary" : ""}`}
          onClick={() => setIsPlaying((p) => !p)}
        >
          {isPlaying ? "⏸ Pause" : "▶ Play 24h"}
        </button>
        <input
          type="range"
          min={-24}
          max={0}
          step={1}
          value={-hoursAgo}
          onChange={(e) => {
            setIsPlaying(false);
            onChangeHoursAgo(-parseInt(e.target.value, 10));
          }}
          onPointerUp={(e) => e.currentTarget.blur()}
          onMouseUp={(e) => e.currentTarget.blur()}
        />
        <span className="badge timeline-badge">
          {hoursAgo === 0 ? "Now (LIVE)" : `-${hoursAgo}h Snapshot`}
        </span>
      </div>

      <div className="map-legend">
        <span className="colorbar-wrap">
          <span>{isCityPriorGlow ? `${pMeta.label} Prior` : pMeta.label}</span>
          <span className={isCityPriorGlow ? "colorbar-bar-prior" : "colorbar-bar-aqi"} />
          <span>{isCityPriorGlow ? "High t/yr" : pMeta.maxLbl}</span>
        </span>
        <span>
          <span className="legend-dot" style={{ background: "#22c55e" }} />
          Clicked Pin
        </span>
        <span>
          <span className="legend-dot" style={{ background: "#38bdf8" }} />
          0.01° Hub / CPCB
        </span>
        <span>
          <span className="legend-dot" style={{ background: "#fbbf24" }} />
          Plant / Repaired
        </span>
        <span>
          <span className="legend-dot" style={{ background: "#f43f5e" }} />
          FIRMS Fire
        </span>
      </div>
    </div>
  );
}
