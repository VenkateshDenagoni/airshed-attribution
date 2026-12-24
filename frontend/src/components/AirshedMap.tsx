import { useEffect, useMemo, useRef, useState } from "react";
import L from "leaflet";
import type {
  AttributionResponse,
  HealthResponse,
  IndiaOverviewResponse,
} from "../api/client";

interface AirshedMapProps {
  viewMode: "city" | "india";
  health: HealthResponse | null;
  indiaOverview: IndiaOverviewResponse | null;
  attribution: AttributionResponse | null;
  selectedLat: number;
  selectedLon: number;
  focusIndiaTarget?: { lat: number; lon: number; label: string } | null;
  onSelectCoordinate: (lat: number, lon: number) => void;
  onSelectIndiaCity: (city: string) => void;
}

interface PlumeProperties {
  fetch_km?: number;
  wind_speed_ms?: number;
  pblh_m?: number;
  shells?: {
    mid?: number[][];
    core?: number[][];
  };
  centerline?: [number, number][];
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

/** Ray-casting point-in-polygon check on [lon, lat] GeoJSON ring. */
function isPointInPlume(lat: number, lon: number, ring?: number[][]): boolean {
  if (!ring || ring.length < 3) return false;
  let inside = false;
  for (let i = 0, j = ring.length - 1; i < ring.length; j = i++) {
    const xi = ring[i][0];
    const yi = ring[i][1];
    const xj = ring[j][0];
    const yj = ring[j][1];
    const intersect =
      yi > lat !== yj > lat && lon < ((xj - xi) * (lat - yi)) / (yj - yi + 1e-12) + xi;
    if (intersect) inside = !inside;
  }
  return inside;
}

/** Perceptual thermal RGBA lookup for smoothed emission intensity t in [0, 1]. */
function sampleThermalRgba(t: number): [number, number, number, number] {
  const c = Math.max(0, Math.min(1, t));
  if (c < 0.08) return [0, 0, 0, 0];

  const stops: Array<[number, number, number, number]> = [
    [0.08, 14, 116, 144],  // deep teal
    [0.32, 6, 182, 212],   // cyan glow
    [0.56, 245, 158, 11],  // warm amber
    [0.80, 249, 115, 22],  // bright orange
    [1.00, 244, 63, 94],   // hot rose-coral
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
  const r = Math.round(lo[1] + (hi[1] - lo[1]) * f);
  const g = Math.round(lo[2] + (hi[2] - lo[2]) * f);
  const b = Math.round(lo[3] + (hi[3] - lo[3]) * f);
  // Smooth alpha curve: gentle mist on low roads, clear vivid cores on industrial corridors
  const alphaNorm = Math.pow((c - 0.08) / 0.92, 0.78);
  const a = Math.round(165 * alphaNorm);
  return [r, g, b, a];
}

/**
 * Convert discrete 0.01 deg grid cells into a bilinearly interpolated,
 * Gaussian-smoothed continuous RGBA overlay texture.
 */
function buildSmoothedHeatmapOverlay(
  cells: Array<{ midlong: number; midlat: number; pm2_5_tpy: number }>
): { url: string; bounds: L.LatLngBoundsExpression; maxTpy: number } | null {
  if (cells.length === 0) return null;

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
    const tpy = Math.max(0, c.pm2_5_tpy);
    if (tpy > maxTpy) maxTpy = tpy;
    const lv = Math.log1p(tpy);
    rawGrid[iy * nx + ix] = lv;
    if (lv > maxLog) maxLog = lv;
  }

  // Two gentle 3x3 Gaussian blur passes eliminate harsh 1 km pixel steps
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

  // Bilinearly upsample onto 360x360 smooth RGBA canvas (y=0 maps to maxLat North)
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
    const m = 0.08;
    const d = Math.min(u, 1 - u);
    if (d >= m) return 1;
    const t = Math.max(0, d / m);
    return 0.5 - 0.5 * Math.cos(Math.PI * t);
  };

  for (let py = 0; py < outH; py++) {
    const vyFade = edgeFade(py / (outH - 1));
    const gy = (1 - py / (outH - 1)) * (ny - 1);
    const y0 = Math.floor(gy);
    const y1 = Math.min(ny - 1, y0 + 1);
    const fy = gy - y0;

    for (let pxX = 0; pxX < outW; pxX++) {
      const gx = (pxX / (outW - 1)) * (nx - 1);
      const x0 = Math.floor(gx);
      const x1 = Math.min(nx - 1, x0 + 1);
      const fx = gx - x0;

      const v00 = grid[y0 * nx + x0];
      const v10 = grid[y0 * nx + x1];
      const v01 = grid[y1 * nx + x0];
      const v11 = grid[y1 * nx + x1];
      const interp =
        v00 * (1 - fx) * (1 - fy) +
        v10 * fx * (1 - fy) +
        v01 * (1 - fx) * fy +
        v11 * fx * fy;

      const [r, g, b, a] = sampleThermalRgba(interp / scaleNorm);
      const fade = vyFade * edgeFade(pxX / (outW - 1));
      const idx = (py * outW + pxX) * 4;
      px[idx] = r;
      px[idx + 1] = g;
      px[idx + 2] = b;
      px[idx + 3] = Math.round(a * fade);
    }
  }
  ctx.putImageData(imgData, 0, 0);

  const dLat = (latSet[ny - 1] - latSet[0]) / (ny - 1);
  const dLon = (lonSet[nx - 1] - lonSet[0]) / (nx - 1);
  const bounds: L.LatLngBoundsExpression = [
    [latSet[0] - dLat * 0.5, lonSet[0] - dLon * 0.5],
    [latSet[ny - 1] + dLat * 0.5, lonSet[nx - 1] + dLon * 0.5],
  ];
  return { url: canvas.toDataURL("image/png"), bounds, maxTpy };
}

export function AirshedMap({
  viewMode,
  health,
  indiaOverview,
  attribution,
  selectedLat,
  selectedLon,
  focusIndiaTarget,
  onSelectCoordinate,
  onSelectIndiaCity,
}: AirshedMapProps) {
  const containerRef = useRef<HTMLDivElement | null>(null);
  const mapRef = useRef<L.Map | null>(null);
  const canvasRendererRef = useRef<L.Canvas | null>(null);
  const heatmapLayerRef = useRef<L.LayerGroup | null>(null);
  const markerLayerRef = useRef<L.LayerGroup | null>(null);
  const dynamicLayerRef = useRef<L.LayerGroup | null>(null);
  const prevViewSignatureRef = useRef<string>("");

  const [layers, setLayers] = useState({
    heatmap: true,
    cone: true,
    stations: true,
    factories: true,
    fires: true,
  });

  const viewModeRef = useRef(viewMode);
  viewModeRef.current = viewMode;
  const onSelectCoordRef = useRef(onSelectCoordinate);
  onSelectCoordRef.current = onSelectCoordinate;
  const onSelectIndiaCityRef = useRef(onSelectIndiaCity);
  onSelectIndiaCityRef.current = onSelectIndiaCity;

  const smoothedHeatmap = useMemo(
    () => (health ? buildSmoothedHeatmapOverlay(health.grid_heatmap) : null),
    [health]
  );

  const outerPlumeRing = useMemo(() => {
    const geom = attribution?.upwind_plume_geojson?.geometry as
      | { coordinates?: number[][][] }
      | undefined;
    return geom?.coordinates?.[0];
  }, [attribution]);

  const upwindCounts = useMemo(() => {
    if (!health || !outerPlumeRing) return { factories: 0, fires: 0 };
    const factories = health.point_sources.filter((p) =>
      isPointInPlume(p.latitude, p.longitude, outerPlumeRing)
    ).length;
    const fires = health.firms_fires.filter((f) =>
      isPointInPlume(f.latitude, f.longitude, outerPlumeRing)
    ).length;
    return { factories, fires };
  }, [health, outerPlumeRing]);

  useEffect(() => {
    if (!containerRef.current || mapRef.current) return;

    const renderer = L.canvas({ padding: 0.5, tolerance: 10 });
    canvasRendererRef.current = renderer;

    const map = L.map(containerRef.current, {
      center: [selectedLat, selectedLon],
      zoom: 11,
      zoomControl: true,
      preferCanvas: true,
    });

    L.tileLayer("https://tile.openstreetmap.org/{z}/{x}/{y}.png", {
      attribution: "&copy; OpenStreetMap · CPCB · Climate TRACE · NASA FIRMS",
      maxZoom: 18,
      className: "dark-osm-tiles",
    }).addTo(map);

    heatmapLayerRef.current = L.layerGroup().addTo(map);
    dynamicLayerRef.current = L.layerGroup().addTo(map);
    markerLayerRef.current = L.layerGroup().addTo(map);

    map.on("click", (ev: L.LeafletMouseEvent) => {
      if (viewModeRef.current === "city") {
        onSelectCoordRef.current(ev.latlng.lat, ev.latlng.lng);
      }
    });

    mapRef.current = map;
    return () => {
      map.remove();
      mapRef.current = null;
    };
  }, []);

  // Re-center viewport when switching between India Overview and City Airshed
  useEffect(() => {
    const map = mapRef.current;
    if (!map) return;

    const sig = viewMode === "india" ? "india" : `city:${health?.city ?? "default"}`;
    if (prevViewSignatureRef.current === sig) return;
    prevViewSignatureRef.current = sig;

    if (viewMode === "india") {
      map.setView([21.6, 79.2], 5, { animate: true });
    } else if (health) {
      map.setView([health.center_lat, health.center_lon], 11, { animate: true });
    }
  }, [viewMode, health?.city, health?.center_lat, health?.center_lon]);

  // Fly to searched Indian city in All-India view
  useEffect(() => {
    const map = mapRef.current;
    if (!map || viewMode !== "india" || !focusIndiaTarget) return;
    map.setView([focusIndiaTarget.lat, focusIndiaTarget.lon], 9, { animate: true });
  }, [viewMode, focusIndiaTarget]);

  // Render smoothed continuous heatmap texture in City View
  useEffect(() => {
    const heatGroup = heatmapLayerRef.current;
    if (!heatGroup) return;
    heatGroup.clearLayers();
    if (viewMode !== "city" || !layers.heatmap || !smoothedHeatmap) return;
    L.imageOverlay(smoothedHeatmap.url, smoothedHeatmap.bounds, {
      opacity: 0.92,
      interactive: false,
    }).addTo(heatGroup);
  }, [viewMode, layers.heatmap, smoothedHeatmap]);

  // Render markers (stations, upwind-highlighted factories, fires, India hubs)
  useEffect(() => {
    const group = markerLayerRef.current;
    const renderer = canvasRendererRef.current;
    if (!group || !renderer) return;
    group.clearLayers();

    if (viewMode === "india") {
      if (!indiaOverview) return;

      if (layers.factories) {
        for (const pt of indiaOverview.point_sources) {
          L.circleMarker([pt.latitude, pt.longitude], {
            renderer,
            radius: 3.4,
            color: "#f59e0b",
            fillColor: "#fbbf24",
            fillOpacity: 0.55,
            weight: 1,
          })
            .bindPopup(
              `<strong>${pt.name}</strong><br/>Climate TRACE: ${pt.sector}<br/>PM2.5: ${pt.emissions_tpy.toFixed(1)} t/yr`
            )
            .addTo(group);
        }
      }

      if (layers.fires) {
        for (const fire of indiaOverview.firms_fires) {
          L.circleMarker([fire.latitude, fire.longitude], {
            renderer,
            radius: 2.8,
            color: "#f43f5e",
            fillColor: "#f43f5e",
            fillOpacity: 0.68,
            weight: 1,
          })
            .bindPopup(`NASA FIRMS Fire<br/>FRP: ${fire.frp.toFixed(1)} MW<br/>Date: ${fire.acq_date}`)
            .addTo(group);
        }
      }

      if (layers.stations) {
        // Draw low-AQI first so severe stations stay visible on top
        const ordered = [...indiaOverview.stations].sort((a, b) => (a.aqi ?? -1) - (b.aqi ?? -1));
        for (const st of ordered) {
          const col = aqiColor(st.aqi);
          L.circleMarker([st.latitude, st.longitude], {
            renderer,
            radius: 4.8,
            color: "#090d16",
            fillColor: col,
            fillOpacity: 0.92,
            weight: 1.1,
          })
            .bindPopup(
              `<strong>${st.station_name ?? st.station_id ?? "CPCB Station"}</strong><br/>` +
                `${st.city}${st.state ? `, ${st.state}` : ""}<br/>` +
                `PM2.5: <b>${st.pm2_5 != null ? `${st.pm2_5} µg/m³` : "N/A"}</b>` +
                `${st.aqi != null ? ` · AQI ${st.aqi} (${st.aqi_category})` : ""}<br/>` +
                `<small>Open CPCB RSS Feed · No API key required</small>`
            )
            .addTo(group);
        }
      }

      for (const hub of indiaOverview.cities) {
        if (hub.trained) {
          L.circleMarker([hub.center_lat, hub.center_lon], {
            renderer,
            radius: 15,
            color: "#38bdf8",
            fillColor: "#38bdf8",
            fillOpacity: 0.16,
            weight: 1.5,
            interactive: false,
          }).addTo(group);
        }
        const hubColor = hub.trained ? "#38bdf8" : "#94a3b8";
        const marker = L.circleMarker([hub.center_lat, hub.center_lon], {
          renderer,
          radius: hub.trained ? 9 : 6.5,
          color: "#ffffff",
          fillColor: hubColor,
          fillOpacity: 0.96,
          weight: hub.trained ? 2.5 : 1.5,
        });

        const label = hub.trained
          ? `${hub.city} · ${hub.mean_pm25 != null ? `${hub.mean_pm25} µg/m³` : "Ready"} (Click for 5-Stage)`
          : `${hub.city} · Live CPCB (${hub.station_count} stns)`;
        marker.bindTooltip(label, { direction: "top", offset: [0, -7] });
        marker.on("click", () => {
          if (hub.trained) onSelectIndiaCityRef.current(hub.city);
          else marker.openPopup();
        });
        marker.bindPopup(
          `<strong>${hub.city} Airshed</strong><br/>` +
            `Live CPCB Stations: ${hub.station_count} (0 API keys)<br/>` +
            `Mean PM2.5: ${hub.mean_pm25 != null ? `${hub.mean_pm25} µg/m³ (AQI ${hub.aqi})` : "N/A"}`
        );
        marker.addTo(group);
      }
      return;
    }

    if (!health) return;

    if (layers.factories) {
      for (const pt of health.point_sources) {
        const inside = isPointInPlume(pt.latitude, pt.longitude, outerPlumeRing);
        const baseR = Math.min(8.5, 4 + Math.log10(Math.max(pt.emissions_tpy, 10)));
        L.circleMarker([pt.latitude, pt.longitude], {
          renderer,
          radius: inside ? baseR + 1.5 : baseR,
          color: inside ? "#fef08a" : "#f59e0b",
          fillColor: inside ? "#f59e0b" : "#fbbf24",
          fillOpacity: outerPlumeRing ? (inside ? 0.95 : 0.42) : 0.78,
          weight: inside ? 2.2 : 1.2,
        })
          .bindPopup(
            `<strong>${pt.name}</strong>${inside ? ` <span style="color:#38bdf8">[Upwind of Receptor]</span>` : ""}` +
              `<br/>Sector: ${pt.sector} (${pt.subsector})<br/>PM2.5: ${pt.emissions_tpy.toFixed(1)} t/yr`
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
          .bindPopup(
            `Active Fire (FIRMS)${inside ? ` <span style="color:#fda4af">[Upwind]</span>` : ""}<br/>FRP: ${fire.frp} MW<br/>Date: ${fire.acq_date}`
          )
          .addTo(group);
      }
    }

    if (layers.stations) {
      for (const st of health.stations) {
        L.circleMarker([st.latitude, st.longitude], {
          renderer,
          radius: 5.5,
          color: "#ffffff",
          fillColor: "#38bdf8",
          fillOpacity: 0.96,
          weight: 1.8,
        })
          .bindPopup(
            `<strong>${st.station_id}</strong><br/>Cleaned PM2.5: ${st.pm2_5_cleaned} µg/m³<br/>Regional drift: ${st.c_regional_pred} µg/m³`
          )
          .addTo(group);
      }
    }
  }, [viewMode, health, indiaOverview, outerPlumeRing, layers.factories, layers.fires, layers.stations]);

  // Render smooth Gaussian-plume shells + animated trajectory + clicked receptor pin
  useEffect(() => {
    const group = dynamicLayerRef.current;
    if (!group) return;
    group.clearLayers();
    if (viewMode !== "city") return;

    if (layers.cone && attribution?.upwind_plume_geojson) {
      const props = (attribution.upwind_plume_geojson.properties ?? {}) as PlumeProperties;
      const toLatLngs = (ring: number[][]): L.LatLngExpression[] =>
        ring.map(([lon, lat]) => [lat, lon] as [number, number]);

      if (outerPlumeRing) {
        L.polygon(toLatLngs(outerPlumeRing), {
          color: "#38bdf8",
          weight: 1.4,
          opacity: 0.72,
          dashArray: "5 5",
          fillColor: "#0284c7",
          fillOpacity: 0.09,
          interactive: false,
        }).addTo(group);
      }
      if (props.shells?.mid) {
        L.polygon(toLatLngs(props.shells.mid), {
          stroke: false,
          fillColor: "#38bdf8",
          fillOpacity: 0.14,
          interactive: false,
        }).addTo(group);
      }
      if (props.shells?.core) {
        L.polygon(toLatLngs(props.shells.core), {
          stroke: false,
          fillColor: "#67e8f9",
          fillOpacity: 0.19,
          interactive: false,
        }).addTo(group);
      }

      const linePts = props.centerline ?? [
        [selectedLat - attribution.v_wind * 0.03, selectedLon - attribution.u_wind * 0.03],
        [selectedLat, selectedLon],
      ];
      L.polyline(linePts, {
        color: "#67e8f9",
        weight: 2.2,
        opacity: 0.9,
        className: "plume-flow-line",
        interactive: false,
      }).addTo(group);

      // Subtle chevron arrowhead anchored just upwind of receptor
      const [tail, head] = linePts;
      const ang = Math.atan2(head[0] - tail[0], head[1] - tail[1]);
      const headLen = 0.011;
      const w1: [number, number] = [
        head[0] - headLen * Math.sin(ang - 0.52),
        head[1] - headLen * Math.cos(ang - 0.52),
      ];
      const w2: [number, number] = [
        head[0] - headLen * Math.sin(ang + 0.52),
        head[1] - headLen * Math.cos(ang + 0.52),
      ];
      L.polyline([w1, head, w2], {
        color: "#cffafe",
        weight: 2.2,
        opacity: 0.95,
        interactive: false,
      }).addTo(group);
    }

    // Outer glow halo around selected receptor pin
    L.circleMarker([selectedLat, selectedLon], {
      radius: 14,
      stroke: false,
      fillColor: "#22c55e",
      fillOpacity: 0.25,
      interactive: false,
    }).addTo(group);

    L.circleMarker([selectedLat, selectedLon], {
      radius: 7.5,
      color: "#ffffff",
      fillColor: "#22c55e",
      fillOpacity: 0.98,
      weight: 2.2,
    })
      .bindTooltip(
        attribution
          ? `${attribution.total_pm25_ug.toFixed(1)} µg/m³ · AQI ${attribution.aqi}`
          : "Selected receptor",
        { permanent: true, direction: "top", offset: [0, -10], className: "receptor-tooltip" }
      )
      .addTo(group);
  }, [viewMode, layers.cone, attribution, outerPlumeRing, selectedLat, selectedLon]);

  const toggleLayer = (key: keyof typeof layers) =>
    setLayers((prev) => ({ ...prev, [key]: !prev[key] }));

  const plumeProps = (attribution?.upwind_plume_geojson?.properties ?? {}) as PlumeProperties;

  return (
    <div className="card map-card">
      <div className="card-header">
        <h2>
          {viewMode === "india"
            ? "All-India Live Air Quality (0 API Keys)"
            : `${health?.city ?? "City"} 0.01° Smoothed Airshed & Plume`}
        </h2>
        <div className="layer-toggles">
          {viewMode === "city" && (
            <>
              <button
                type="button"
                className={`chip-toggle ${layers.heatmap ? "active" : ""}`}
                onClick={() => toggleLayer("heatmap")}
              >
                Heatmap
              </button>
              <button
                type="button"
                className={`chip-toggle ${layers.cone ? "active" : ""}`}
                onClick={() => toggleLayer("cone")}
              >
                Plume Cone
              </button>
            </>
          )}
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

      <div className="map-stage">
        <div ref={containerRef} className="map-container" />
        {viewMode === "city" && attribution && (
          <div className="map-hud-pill">
            <span>
              {selectedLat.toFixed(4)}°N, {selectedLon.toFixed(4)}°E
            </span>
            {plumeProps.fetch_km != null && (
              <span>· Fetch {plumeProps.fetch_km.toFixed(0)} km</span>
            )}
            {(upwindCounts.factories > 0 || upwindCounts.fires > 0) && (
              <span className="hud-highlight">
                · Upwind: {upwindCounts.factories} plants, {upwindCounts.fires} fires
              </span>
            )}
          </div>
        )}
      </div>

      {viewMode === "india" ? (
        <div className="map-legend">
          <span>
            <span className="legend-dot" style={{ background: "#22c55e" }} />
            Good (0–50)
          </span>
          <span>
            <span className="legend-dot" style={{ background: "#84cc16" }} />
            Satisfactory (51–100)
          </span>
          <span>
            <span className="legend-dot" style={{ background: "#eab308" }} />
            Moderate (101–200)
          </span>
          <span>
            <span className="legend-dot" style={{ background: "#f97316" }} />
            Poor (201–300)
          </span>
          <span>
            <span className="legend-dot" style={{ background: "#ef4444" }} />
            Very Poor / Severe (301+)
          </span>
          <span>
            <span className="legend-dot" style={{ background: "#38bdf8" }} />
            5-Stage Hub (Click)
          </span>
          <span>
            <span className="legend-dot" style={{ background: "#fbbf24" }} />
            Climate TRACE
          </span>
          <span>
            <span className="legend-dot" style={{ background: "#f43f5e" }} />
            NASA FIRMS Fires
          </span>
        </div>
      ) : (
        <div className="map-legend">
          <span className="colorbar-wrap">
            <span>Prior PM2.5</span>
            <span className="colorbar-bar" />
            <span>{smoothedHeatmap ? `${Math.round(smoothedHeatmap.maxTpy)} t/yr` : "High"}</span>
          </span>
          <span>
            <span className="legend-dot" style={{ background: "#22c55e" }} />
            Receptor &amp; Plume
          </span>
          <span>
            <span className="legend-dot" style={{ background: "#38bdf8" }} />
            CPCB ({health?.station_count ?? 0})
          </span>
          <span>
            <span className="legend-dot" style={{ background: "#fbbf24" }} />
            Factories
          </span>
          <span>
            <span className="legend-dot" style={{ background: "#f43f5e" }} />
            FIRMS Fires
          </span>
        </div>
      )}
    </div>
  );
}
