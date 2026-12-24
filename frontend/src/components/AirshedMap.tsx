import { useEffect, useRef } from "react";
import L from "leaflet";
import type { AttributionResponse, HealthResponse } from "../api/client";

interface AirshedMapProps {
  health: HealthResponse | null;
  attribution: AttributionResponse | null;
  selectedLat: number;
  selectedLon: number;
  onSelectCoordinate: (lat: number, lon: number) => void;
}

function heatColor(tpy: number): string {
  const logVal = Math.log1p(Math.max(tpy, 0));
  if (logVal > 4.2) return "#f97316";
  if (logVal > 3.2) return "#eab308";
  if (logVal > 2.2) return "#06b6d4";
  if (logVal > 1.2) return "#2563eb";
  return "#1e293b";
}

export function AirshedMap({
  health,
  attribution,
  selectedLat,
  selectedLon,
  onSelectCoordinate,
}: AirshedMapProps) {
  const containerRef = useRef<HTMLDivElement | null>(null);
  const mapRef = useRef<L.Map | null>(null);
  const staticLayerRef = useRef<L.LayerGroup | null>(null);
  const dynamicLayerRef = useRef<L.LayerGroup | null>(null);

  useEffect(() => {
    if (!containerRef.current || mapRef.current) return;

    const map = L.map(containerRef.current, {
      center: [selectedLat, selectedLon],
      zoom: 11,
      zoomControl: true,
    });

    L.tileLayer("https://{s}.basemaps.cartocdn.com/dark_all/{z}/{x}/{y}{r}.png", {
      attribution: "&copy; OpenStreetMap &copy; CARTO",
      maxZoom: 18,
    }).addTo(map);

    staticLayerRef.current = L.layerGroup().addTo(map);
    dynamicLayerRef.current = L.layerGroup().addTo(map);

    map.on("click", (ev: L.LeafletMouseEvent) => {
      onSelectCoordinate(ev.latlng.lat, ev.latlng.lng);
    });

    mapRef.current = map;
    return () => {
      map.remove();
      mapRef.current = null;
    };
  }, []);

  // Render static 1 km grid cells, CPCB stations, Climate TRACE facilities, and FIRMS fires
  useEffect(() => {
    const group = staticLayerRef.current;
    if (!group || !health) return;
    group.clearLayers();

    // 1 km (0.01 deg) prior heatmap cells
    for (const cell of health.grid_heatmap) {
      if (cell.pm2_5_tpy < 0.5) continue;
      const bounds: L.LatLngBoundsExpression = [
        [cell.midlat - 0.005, cell.midlong - 0.005],
        [cell.midlat + 0.005, cell.midlong + 0.005],
      ];
      L.rectangle(bounds, {
        stroke: false,
        fillColor: heatColor(cell.pm2_5_tpy),
        fillOpacity: Math.min(0.45, 0.1 + Math.log1p(cell.pm2_5_tpy) * 0.065),
        interactive: false,
      }).addTo(group);
    }

    // Climate TRACE industrial point sources
    for (const pt of health.point_sources) {
      L.circleMarker([pt.latitude, pt.longitude], {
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

    // NASA FIRMS active fire detections
    for (const fire of health.firms_fires) {
      L.circleMarker([fire.latitude, fire.longitude], {
        radius: 4,
        color: "#ef4444",
        fillColor: "#ef4444",
        fillOpacity: 0.85,
        weight: 1,
      })
        .bindPopup(`Active Fire (FIRMS)<br/>FRP: ${fire.frp} MW<br/>Date: ${fire.acq_date}`)
        .addTo(group);
    }

    // CPCB/TSPCB monitoring stations
    for (const st of health.stations) {
      L.circleMarker([st.latitude, st.longitude], {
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
  }, [health]);

  // Render dynamic upwind plume cone, wind vector, and selected query pin
  useEffect(() => {
    const group = dynamicLayerRef.current;
    if (!group) return;
    group.clearLayers();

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

      // Draw wind vector line showing incoming wind trajectory
      const scale = 0.025;
      const tipLat = selectedLat - attribution.v_wind * scale;
      const tipLon = selectedLon - attribution.u_wind * scale;
      L.polyline(
        [
          [tipLat, tipLon],
          [selectedLat, selectedLon],
        ],
        { color: "#a5f3fc", weight: 2.5, opacity: 0.9, interactive: false }
      ).addTo(group);
    }

    L.circleMarker([selectedLat, selectedLon], {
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
  }, [attribution, selectedLat, selectedLon]);

  return (
    <div className="card">
      <div className="card-header">
        <h2>Airshed Receptor &amp; Upwind Plume Map (0.01° Grid)</h2>
        <span className="badge">
          {selectedLat.toFixed(4)}° N, {selectedLon.toFixed(4)}° E
          {attribution ? ` · ${attribution.inference_ms.toFixed(0)} ms` : ""}
        </span>
      </div>
      <div ref={containerRef} className="map-container" />
      <div className="map-legend">
        <span>
          <span className="legend-dot" style={{ background: "#4ade80" }} />
          Clicked Receptor + Upwind Cone
        </span>
        <span>
          <span className="legend-dot" style={{ background: "#38bdf8" }} />
          CPCB Stations ({health?.station_count ?? 0})
        </span>
        <span>
          <span className="legend-dot" style={{ background: "#fbbf24" }} />
          Climate TRACE Point Sources
        </span>
        <span>
          <span className="legend-dot" style={{ background: "#ef4444" }} />
          NASA FIRMS Fires
        </span>
      </div>
    </div>
  );
}
