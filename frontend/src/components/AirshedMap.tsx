import { useEffect, useRef } from "react";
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
  onSelectCoordinate: (lat: number, lon: number) => void;
  onSelectIndiaCity: (city: string) => void;
}

function heatColor(tpy: number): string {
  const logVal = Math.log1p(Math.max(tpy, 0));
  if (logVal > 4.2) return "#f97316";
  if (logVal > 3.2) return "#eab308";
  if (logVal > 2.2) return "#06b6d4";
  if (logVal > 1.2) return "#2563eb";
  return "#1e293b";
}

function aqiColor(aqi: number | null): string {
  if (aqi == null) return "#64748b";
  if (aqi <= 50) return "#22c55e";
  if (aqi <= 100) return "#84cc16";
  if (aqi <= 200) return "#eab308";
  if (aqi <= 300) return "#f97316";
  if (aqi <= 400) return "#ef4444";
  return "#991b1b";
}

export function AirshedMap({
  viewMode,
  health,
  indiaOverview,
  attribution,
  selectedLat,
  selectedLon,
  onSelectCoordinate,
  onSelectIndiaCity,
}: AirshedMapProps) {
  const containerRef = useRef<HTMLDivElement | null>(null);
  const mapRef = useRef<L.Map | null>(null);
  const canvasRendererRef = useRef<L.Canvas | null>(null);
  const staticLayerRef = useRef<L.LayerGroup | null>(null);
  const dynamicLayerRef = useRef<L.LayerGroup | null>(null);
  const prevViewSignatureRef = useRef<string>("");

  const viewModeRef = useRef(viewMode);
  viewModeRef.current = viewMode;
  const onSelectCoordRef = useRef(onSelectCoordinate);
  onSelectCoordRef.current = onSelectCoordinate;
  const onSelectIndiaCityRef = useRef(onSelectIndiaCity);
  onSelectIndiaCityRef.current = onSelectIndiaCity;

  useEffect(() => {
    if (!containerRef.current || mapRef.current) return;

    const renderer = L.canvas({ padding: 0.5, tolerance: 8 });
    canvasRendererRef.current = renderer;

    const map = L.map(containerRef.current, {
      center: [selectedLat, selectedLon],
      zoom: 11,
      zoomControl: true,
      preferCanvas: true,
    });

    L.tileLayer("https://tile.openstreetmap.org/{z}/{x}/{y}.png", {
      attribution: "&copy; OpenStreetMap contributors · CPCB · Climate TRACE · NASA FIRMS",
      maxZoom: 18,
      className: "dark-osm-tiles",
    }).addTo(map);

    staticLayerRef.current = L.layerGroup().addTo(map);
    dynamicLayerRef.current = L.layerGroup().addTo(map);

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

  // Re-center viewport when switching between India Overview and a City Airshed
  useEffect(() => {
    const map = mapRef.current;
    if (!map) return;

    const sig = viewMode === "india" ? "india" : `city:${health?.city ?? "default"}`;
    if (prevViewSignatureRef.current === sig) return;
    prevViewSignatureRef.current = sig;

    if (viewMode === "india") {
      map.setView([21.4, 79.0], 5, { animate: true });
    } else if (health) {
      map.setView([health.center_lat, health.center_lon], 11, { animate: true });
    }
  }, [viewMode, health?.city, health?.center_lat, health?.center_lon]);

  // Render Canvas layers cleanly for either India Overview or City 0.01 deg Airshed
  useEffect(() => {
    const group = staticLayerRef.current;
    const renderer = canvasRendererRef.current;
    if (!group || !renderer) return;
    group.clearLayers();

    if (viewMode === "india") {
      if (!indiaOverview) return;

      // Industrial facilities (Climate TRACE India)
      for (const pt of indiaOverview.point_sources) {
        L.circleMarker([pt.latitude, pt.longitude], {
          renderer,
          radius: 3.5,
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

      // Active thermal hotspots (NASA FIRMS India)
      for (const fire of indiaOverview.firms_fires) {
        L.circleMarker([fire.latitude, fire.longitude], {
          renderer,
          radius: 3,
          color: "#f43f5e",
          fillColor: "#f43f5e",
          fillOpacity: 0.7,
          weight: 1,
        })
          .bindPopup(`NASA FIRMS Fire<br/>FRP: ${fire.frp.toFixed(1)} MW<br/>Date: ${fire.acq_date}`)
          .addTo(group);
      }

      // All ~569 live CPCB stations across India (0 API keys)
      for (const st of indiaOverview.stations) {
        const col = aqiColor(st.aqi);
        L.circleMarker([st.latitude, st.longitude], {
          renderer,
          radius: 4.8,
          color: "#0f172a",
          fillColor: col,
          fillOpacity: 0.9,
          weight: 1,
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

      // Clickable regional airshed hubs
      for (const hub of indiaOverview.cities) {
        const hubColor = hub.trained ? "#38bdf8" : "#94a3b8";
        const marker = L.circleMarker([hub.center_lat, hub.center_lon], {
          renderer,
          radius: hub.trained ? 10 : 7,
          color: "#ffffff",
          fillColor: hubColor,
          fillOpacity: 0.95,
          weight: hub.trained ? 2.5 : 1.5,
        });

        const label = hub.trained
          ? `${hub.city} · ${hub.mean_pm25 != null ? `${hub.mean_pm25} µg/m³` : "Ready"} (Click for 5-Stage View)`
          : `${hub.city} · Live CPCB Ready (${hub.station_count} stns)`;
        marker.bindTooltip(label, { direction: "top", offset: [0, -6] });

        marker.on("click", () => {
          if (hub.trained) {
            onSelectIndiaCityRef.current(hub.city);
          } else {
            marker.openPopup();
          }
        });
        marker.bindPopup(
          `<strong>${hub.city} Airshed</strong><br/>` +
            `Live CPCB Stations: ${hub.station_count} (No API key)<br/>` +
            `Mean PM2.5: ${hub.mean_pm25 != null ? `${hub.mean_pm25} µg/m³ (AQI ${hub.aqi})` : "N/A"}<br/>` +
            (hub.trained
              ? `<b>5-Stage Attribution Model: Prebuilt &amp; Ready</b>`
              : `Run <code>python -m ml.pipeline --city ${hub.city}</code> to unlock 0.01° Sankey attribution.`)
        );
        marker.addTo(group);
      }
      return;
    }

    if (!health) return;

    // 1 km (0.01 deg) prior heatmap cells rendered via Canvas
    for (const cell of health.grid_heatmap) {
      if (cell.pm2_5_tpy < 0.5) continue;
      const bounds: L.LatLngBoundsExpression = [
        [cell.midlat - 0.005, cell.midlong - 0.005],
        [cell.midlat + 0.005, cell.midlong + 0.005],
      ];
      L.rectangle(bounds, {
        renderer,
        stroke: false,
        fillColor: heatColor(cell.pm2_5_tpy),
        fillOpacity: Math.min(0.45, 0.1 + Math.log1p(cell.pm2_5_tpy) * 0.065),
        interactive: false,
      }).addTo(group);
    }

    for (const pt of health.point_sources) {
      L.circleMarker([pt.latitude, pt.longitude], {
        renderer,
        radius: Math.min(9, 4 + Math.log10(Math.max(pt.emissions_tpy, 10))),
        color: "#f59e0b",
        fillColor: "#fbbf24",
        fillOpacity: 0.75,
        weight: 1.5,
      })
        .bindPopup(
          `<strong>${pt.name}</strong><br/>Sector: ${pt.sector} (${pt.subsector})<br/>PM2.5: ${pt.emissions_tpy.toFixed(1)} t/yr`
        )
        .addTo(group);
    }

    for (const fire of health.firms_fires) {
      L.circleMarker([fire.latitude, fire.longitude], {
        renderer,
        radius: 4,
        color: "#ef4444",
        fillColor: "#ef4444",
        fillOpacity: 0.85,
        weight: 1,
      })
        .bindPopup(`Active Fire (FIRMS)<br/>FRP: ${fire.frp} MW<br/>Date: ${fire.acq_date}`)
        .addTo(group);
    }

    for (const st of health.stations) {
      L.circleMarker([st.latitude, st.longitude], {
        renderer,
        radius: 6,
        color: "#ffffff",
        fillColor: "#38bdf8",
        fillOpacity: 0.95,
        weight: 1.8,
      })
        .bindPopup(
          `<strong>${st.station_id}</strong><br/>Cleaned PM2.5: ${st.pm2_5_cleaned} µg/m³<br/>Regional prior: ${st.c_regional_pred} µg/m³`
        )
        .addTo(group);
    }
  }, [viewMode, health, indiaOverview]);

  // Render dynamic upwind plume cone, wind arrowhead, and selected receptor pin in City mode
  useEffect(() => {
    const group = dynamicLayerRef.current;
    const renderer = canvasRendererRef.current;
    if (!group || !renderer) return;
    group.clearLayers();

    if (viewMode !== "city") return;

    if (attribution?.upwind_plume_geojson) {
      L.geoJSON(attribution.upwind_plume_geojson as GeoJSON.GeoJsonObject, {
        style: {
          color: "#38bdf8",
          weight: 2,
          dashArray: "5 4",
          fillColor: "#38bdf8",
          fillOpacity: 0.16,
        },
        interactive: false,
      }).addTo(group);

      // Incoming wind shaft + directional V arrowhead pointing onto the clicked receptor
      const scale = 0.025;
      const tailLat = selectedLat - attribution.v_wind * scale;
      const tailLon = selectedLon - attribution.u_wind * scale;
      L.polyline(
        [
          [tailLat, tailLon],
          [selectedLat, selectedLon],
        ],
        { renderer, color: "#a5f3fc", weight: 2.5, opacity: 0.95, interactive: false }
      ).addTo(group);

      const angle = Math.atan2(selectedLat - tailLat, selectedLon - tailLon);
      const headLen = 0.012;
      const wing1: [number, number] = [
        selectedLat - headLen * Math.sin(angle - 0.55),
        selectedLon - headLen * Math.cos(angle - 0.55),
      ];
      const wing2: [number, number] = [
        selectedLat - headLen * Math.sin(angle + 0.55),
        selectedLon - headLen * Math.cos(angle + 0.55),
      ];
      L.polyline([wing1, [selectedLat, selectedLon], wing2], {
        renderer,
        color: "#a5f3fc",
        weight: 2.5,
        opacity: 0.95,
        interactive: false,
      }).addTo(group);
    }

    L.circleMarker([selectedLat, selectedLon], {
      renderer,
      radius: 8,
      color: "#22c55e",
      fillColor: "#4ade80",
      fillOpacity: 0.95,
      weight: 2.5,
    })
      .bindTooltip(
        attribution
          ? `${attribution.total_pm25_ug} µg/m³ (AQI ${attribution.aqi})`
          : "Selected receptor",
        { permanent: true, direction: "top", offset: [0, -8] }
      )
      .addTo(group);
  }, [viewMode, attribution, selectedLat, selectedLon]);

  return (
    <div className="card">
      <div className="card-header">
        <h2>
          {viewMode === "india"
            ? "All-India Live Air Quality (No API Keys)"
            : `${health?.city ?? "City"} 0.01° Airshed & Plume`}
        </h2>
        <span className="badge">
          {viewMode === "india"
            ? `${indiaOverview?.total_stations ?? 0} Stations · ${indiaOverview?.total_cities ?? 0} Cities`
            : `${selectedLat.toFixed(4)}° N, ${selectedLon.toFixed(4)}° E${
                attribution ? ` · ${attribution.inference_ms.toFixed(0)} ms` : ""
              }`}
        </span>
      </div>
      <div ref={containerRef} className="map-container" />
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
            5-Stage City Hub (Click)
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
          <span>
            <span className="legend-dot" style={{ background: "#4ade80" }} />
            Receptor + Upwind Cone
          </span>
          <span>
            <span className="legend-dot" style={{ background: "#38bdf8" }} />
            CPCB Stations ({health?.station_count ?? 0})
          </span>
          <span>
            <span className="legend-dot" style={{ background: "#fbbf24" }} />
            Climate TRACE
          </span>
          <span>
            <span className="legend-dot" style={{ background: "#ef4444" }} />
            NASA FIRMS Fires
          </span>
        </div>
      )}
    </div>
  );
}
