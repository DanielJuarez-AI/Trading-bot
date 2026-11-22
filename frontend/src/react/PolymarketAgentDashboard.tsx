import React, { useEffect, useState } from 'react';
import type { AgentPortfolioState, DecisionRecord } from './types';

export const PolymarketAgentDashboard: React.FC = () => {
  const [agentState, setAgentState] = useState<AgentPortfolioState | null>(null);
  const [windowTiming, setWindowTiming] = useState<any>(null);
  const [latestCycle, setLatestCycle] = useState<any>(null);
  const [llmConfig, setLlmConfig] = useState<any>(null);
  const [riskConfig, setRiskConfig] = useState<any>(null);
  const [liveDecisions, setLiveDecisions] = useState<DecisionRecord[]>([]);
  const [bannerMsg, setBannerMsg] = useState<string>('');

  const fetchAgentDashboard = async () => {
    const res = await fetch('/api/final_agent/status', { credentials: 'same-origin' });
    if (!res.ok) return;
    const data = await res.json();
    setAgentState(data.agent_state);
    setWindowTiming(data.window_timing || null);
    setLatestCycle(data.latest_cycle);
    setLlmConfig(data.llm_config);
    setRiskConfig(data.risk_config);
    setLiveDecisions(data.recent_decisions_live || []);
  };

  useEffect(() => {
    fetchAgentDashboard();
    const timer = setInterval(fetchAgentDashboard, 4000);
    return () => clearInterval(timer);
  }, []);

  const sendControl = async (action: string, liquidateOnStop = false) => {
    const res = await fetch('/api/final_agent/control', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      credentials: 'same-origin',
      body: JSON.stringify({ action, liquidate_on_stop: liquidateOnStop }),
    });
    const data = await res.json();
    setBannerMsg(data.message || `Control ejecutado: ${action}`);
    await fetchAgentDashboard();
  };

  const runLiveCycle = async () => {
    const res = await fetch('/api/final_agent/cycle', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      credentials: 'same-origin',
      body: JSON.stringify({ mode: 'LIVE' }),
    });
    const data = await res.json();
    setBannerMsg(
      data.ok
        ? `Ciclo #${data.cycle_num} completado: ${data.llm?.proposal?.action} (${data.risk?.risk_status})`
        : data.message || 'Ciclo pausado'
    );
    await fetchAgentDashboard();
  };

  if (!agentState) {
    return <div>Cargando Agente Financiero Polymarket (React + TypeScript)...</div>;
  }

  return (
    <section className="agent-panel">
      <header className="agent-top-bar">
        <div>
          <h2>Agente IA Local (Ollama) &bull; Paper $50,000 USDC</h2>
          <div>
            <span>Activo: {agentState.symbol}</span> | <span>Estado: {agentState.status}</span> |{' '}
            <span>Patrimonio: ${agentState.total_equity_usdc.toLocaleString('en-US', { minimumFractionDigits: 2 })} USDC</span>
          </div>
        </div>

        <div className="human-controls">
          <button onClick={() => sendControl(agentState.status === 'RUNNING' ? 'STOP' : 'START', false)}>
            {agentState.status === 'RUNNING' ? 'Detener' : 'Iniciar'}
          </button>
          <button onClick={() => sendControl('PAUSE')}>Pausar</button>
          {agentState.position_shares > 0 && (
            <button onClick={() => sendControl('STOP', true)}>Detener y Liquidar</button>
          )}
          <button onClick={runLiveCycle}>Ejecutar Ciclo</button>
        </div>
      </header>

      {bannerMsg && <div className="agent-banner">{bannerMsg}</div>}

      <div className="cycle-details">
        <p>Última Vela Cerrada: {latestCycle?.candle_iso || '--'} (Edad: {latestCycle?.data_age_sec ?? '--'}s)</p>
        <p>
          Pronóstico Laya: {((latestCycle?.forecast?.model_forecast_prob || 0) * 100).toFixed(2)}% |
          Punto 1: {(latestCycle?.forecast?.point1_model_confidence_pct || 0).toFixed(1)}% (&gt;85%) |
          Punto 2: {(latestCycle?.forecast?.point2_risk_confidence_pct || 0).toFixed(1)}% (&gt;85%)
        </p>
        <p>
          Ventana 5m: {windowTiming?.remaining_sec ?? '--'}s restantes —{' '}
          {windowTiming?.last_minute_locked ? '🔒 ÚLTIMO MINUTO (<60s): DESHABILITADO' : '🟢 HABILITADO'}
        </p>
        <p>Modelo Ollama ({llmConfig?.model_name}): {latestCycle?.llm?.proposal?.action || 'HOLD'}</p>
        <p>Motivo: {latestCycle?.llm?.proposal?.justification || '--'}</p>
        <p>
          Riesgo: {latestCycle?.risk?.risk_status || 'OK_ACTIVE'} (Exposición máx {riskConfig?.max_exposure_pct ?? 20}%) &mdash;{' '}
          {latestCycle?.risk?.reason || '--'}
        </p>
      </div>

      <details className="live-decisions-details">
        <summary>Historial de Decisiones en Vivo ({liveDecisions.length} recientes)</summary>
        <table>
          <thead>
            <tr>
              <th># Ciclo</th>
              <th>Vela</th>
              <th>BTC / CLOB</th>
              <th>Pronóstico</th>
              <th>Ollama</th>
              <th>Riesgo</th>
              <th>Patrimonio</th>
              <th>Justificación</th>
            </tr>
          </thead>
          <tbody>
            {liveDecisions.slice(0, 10).map((d) => (
              <tr key={d.decision_id}>
                <td>#{d.cycle_num}</td>
                <td>{d.candle_iso}</td>
                <td>${Number(d.btc_close).toLocaleString()} ({(Number(d.poly_clob_prob) * 100).toFixed(1)}¢)</td>
                <td>{(Number(d.model_forecast_prob) * 100).toFixed(1)}% ({d.model_signal})</td>
                <td>{d.llm_action}</td>
                <td>{d.risk_status}</td>
                <td>${Number(d.equity_after_usdc).toLocaleString('en-US', { minimumFractionDigits: 2 })}</td>
                <td>{d.llm_justification}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </details>
    </section>
  );
};
export default PolymarketAgentDashboard;
