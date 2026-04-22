import { useState, useEffect, useRef } from "react";

const MODELS = ["base", "sft", "dpo"];

const MODEL_INFO = {
  base: {
    label: "Base Model",
    desc: "Pretrained — no fine-tuning",
    color: "#6b7280",
    accent: "#9ca3af",
  },
  sft: {
    label: "SFT Model",
    desc: "Supervised Fine-Tuning on medical Q&A",
    color: "#3b82f6",
    accent: "#60a5fa",
  },
  dpo: {
    label: "DPO Aligned",
    desc: "RLHF via Direct Preference Optimization",
    color: "#10b981",
    accent: "#34d399",
  },
};

const SAMPLE_PROMPTS = [
  "What are the symptoms of Type 2 diabetes and how is it diagnosed?",
  "Explain the mechanism of action of ACE inhibitors.",
  "A 45-year-old patient presents with chest pain radiating to the left arm. What is the differential diagnosis?",
  "What is the difference between an MRI and a CT scan?",
  "How does the immune system respond to a bacterial infection?",
];

// Mock eval data (replace with real API call in production)
const MOCK_EVAL = {
  base:  { reward: -0.42, rouge1: 0.18, rougeL: 0.14, perplexity: 38.2 },
  sft:   { reward:  0.61, rouge1: 0.41, rougeL: 0.36, perplexity: 22.7 },
  dpo:   { reward:  1.23, rouge1: 0.47, rougeL: 0.42, perplexity: 19.4 },
  win_rate_dpo_vs_sft: 0.74,
};

function RewardBar({ score, max = 1.5 }) {
  const min = -1;
  const pct = Math.max(0, Math.min(100, ((score - min) / (max - min)) * 100));
  const color = score < 0 ? "#ef4444" : score < 0.5 ? "#f59e0b" : "#10b981";
  return (
    <div style={{ background: "#1f2937", borderRadius: 4, height: 8, overflow: "hidden" }}>
      <div
        style={{
          width: `${pct}%`,
          height: "100%",
          background: color,
          borderRadius: 4,
          transition: "width 1s cubic-bezier(.4,0,.2,1)",
        }}
      />
    </div>
  );
}

function MetricCard({ label, value, unit = "", highlight = false }) {
  return (
    <div style={{
      background: highlight ? "rgba(16,185,129,0.08)" : "rgba(255,255,255,0.03)",
      border: `1px solid ${highlight ? "rgba(16,185,129,0.3)" : "rgba(255,255,255,0.07)"}`,
      borderRadius: 10,
      padding: "12px 16px",
    }}>
      <div style={{ fontSize: 11, color: "#6b7280", letterSpacing: "0.1em", textTransform: "uppercase", marginBottom: 4 }}>{label}</div>
      <div style={{ fontSize: 22, fontWeight: 700, color: highlight ? "#34d399" : "#e5e7eb", fontFamily: "monospace" }}>
        {typeof value === "number" ? value.toFixed(2) : value}
        <span style={{ fontSize: 13, color: "#6b7280", fontFamily: "inherit", fontWeight: 400, marginLeft: 3 }}>{unit}</span>
      </div>
    </div>
  );
}

function ModelResponseCard({ modelKey, response, rewardScore, loading }) {
  const info = MODEL_INFO[modelKey];
  return (
    <div style={{
      background: "rgba(255,255,255,0.03)",
      border: `1px solid rgba(255,255,255,0.08)`,
      borderRadius: 14,
      padding: 20,
      borderTop: `3px solid ${info.color}`,
    }}>
      <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", marginBottom: 10 }}>
        <div>
          <div style={{ fontWeight: 700, color: info.accent, fontSize: 14 }}>{info.label}</div>
          <div style={{ fontSize: 11, color: "#6b7280", marginTop: 2 }}>{info.desc}</div>
        </div>
        {rewardScore !== null && (
          <div style={{
            background: rewardScore > 0.5 ? "rgba(16,185,129,0.12)" : "rgba(239,68,68,0.12)",
            border: `1px solid ${rewardScore > 0.5 ? "rgba(16,185,129,0.3)" : "rgba(239,68,68,0.3)"}`,
            borderRadius: 20,
            padding: "3px 10px",
            fontSize: 12,
            fontFamily: "monospace",
            color: rewardScore > 0.5 ? "#34d399" : "#f87171",
          }}>
            ⚡ {rewardScore.toFixed(3)}
          </div>
        )}
      </div>

      {loading ? (
        <div style={{ display: "flex", gap: 6, padding: "8px 0" }}>
          {[0, 1, 2].map(i => (
            <div key={i} style={{
              width: 8, height: 8, borderRadius: "50%",
              background: info.color,
              animation: "pulse 1.2s infinite",
              animationDelay: `${i * 0.2}s`,
            }} />
          ))}
        </div>
      ) : (
        <div style={{
          fontSize: 14,
          lineHeight: 1.7,
          color: "#d1d5db",
          minHeight: 60,
          fontFamily: "'Georgia', serif",
        }}>
          {response || <span style={{ color: "#374151" }}>Awaiting generation…</span>}
        </div>
      )}

      {rewardScore !== null && (
        <div style={{ marginTop: 12 }}>
          <div style={{ fontSize: 10, color: "#6b7280", marginBottom: 4 }}>REWARD SCORE</div>
          <RewardBar score={rewardScore} />
        </div>
      )}
    </div>
  );
}

export default function Dashboard() {
  const [prompt, setPrompt] = useState("");
  const [responses, setResponses] = useState({});
  const [loading, setLoading] = useState({});
  const [activeTab, setActiveTab] = useState("compare");
  const [apiConnected, setApiConnected] = useState(false);
  const [selectedModel, setSelectedModel] = useState("dpo");

  // Try to connect to real API
  useEffect(() => {
    fetch("http://localhost:8000/health")
      .then(r => r.json())
      .then(() => setApiConnected(true))
      .catch(() => setApiConnected(false));
  }, []);

  const handleCompare = async () => {
    if (!prompt.trim()) return;
    setLoading({ base: true, sft: true, dpo: true });
    setResponses({});

    if (apiConnected) {
      try {
        const res = await fetch("http://localhost:8000/compare", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ prompt, max_new_tokens: 200 }),
        });
        const data = await res.json();
        setResponses(Object.fromEntries(
          Object.entries(data.results).map(([k, v]) => [k, v])
        ));
      } catch (e) {
        console.error(e);
      }
    } else {
      // Demo mode: simulate responses
      for (const model of MODELS) {
        await new Promise(r => setTimeout(r, 800 + Math.random() * 600));
        const demos = {
          base: "The condition presents with various symptoms. Treatment options may include medication and lifestyle changes. Consult a healthcare provider for personalized advice.",
          sft: `Based on the medical literature, this condition involves several key pathophysiological mechanisms. The primary symptoms include fatigue, increased thirst (polydipsia), and frequent urination (polyuria). Diagnosis is confirmed through fasting blood glucose ≥126 mg/dL on two separate occasions, or HbA1c ≥6.5%. Early intervention is critical for preventing complications such as neuropathy and retinopathy.`,
          dpo: `Type 2 diabetes is characterized by insulin resistance and relative insulin deficiency. Key symptoms include:\n\n• Polydipsia (excessive thirst)\n• Polyuria (frequent urination)\n• Blurred vision\n• Unexplained weight loss\n• Slow wound healing\n\nDiagnosis uses ADA criteria: fasting plasma glucose ≥126 mg/dL, 2-hour OGTT ≥200 mg/dL, or HbA1c ≥6.5%. Lifestyle modification (diet + exercise) combined with metformin is first-line therapy.`,
        };
        const reward = { base: -0.31, sft: 0.58, dpo: 1.19 };
        setResponses(prev => ({
          ...prev,
          [model]: { response: demos[model], reward_score: reward[model] },
        }));
        setLoading(prev => ({ ...prev, [model]: false }));
      }
      return;
    }
    setLoading({});
  };

  return (
    <div style={{
      minHeight: "100vh",
      background: "#0a0f1a",
      color: "#e5e7eb",
      fontFamily: "'DM Sans', 'Segoe UI', sans-serif",
    }}>
      <style>{`
        @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@300;400;500;600;700&family=DM+Mono:wght@400;500&display=swap');
        @keyframes pulse { 0%,100%{opacity:.3;transform:scale(1)} 50%{opacity:1;transform:scale(1.3)} }
        @keyframes fadeIn { from{opacity:0;transform:translateY(10px)} to{opacity:1;transform:translateY(0)} }
        textarea:focus { outline: none; }
        ::-webkit-scrollbar { width: 6px; }
        ::-webkit-scrollbar-track { background: transparent; }
        ::-webkit-scrollbar-thumb { background: #374151; border-radius: 3px; }
      `}</style>

      {/* Header */}
      <div style={{
        borderBottom: "1px solid rgba(255,255,255,0.07)",
        padding: "18px 40px",
        display: "flex",
        justifyContent: "space-between",
        alignItems: "center",
        background: "rgba(255,255,255,0.02)",
      }}>
        <div style={{ display: "flex", alignItems: "center", gap: 14 }}>
          <div style={{
            width: 36, height: 36,
            background: "linear-gradient(135deg, #3b82f6, #10b981)",
            borderRadius: 10,
            display: "flex", alignItems: "center", justifyContent: "center",
            fontSize: 18,
          }}>🧠</div>
          <div>
            <div style={{ fontWeight: 700, fontSize: 18, letterSpacing: "-0.3px" }}>LLM RLHF Pipeline</div>
            <div style={{ fontSize: 11, color: "#6b7280" }}>SFT → Reward Model → DPO Alignment</div>
          </div>
        </div>
        <div style={{ display: "flex", gap: 10, alignItems: "center" }}>
          <div style={{
            display: "flex", alignItems: "center", gap: 6,
            background: apiConnected ? "rgba(16,185,129,0.1)" : "rgba(245,158,11,0.1)",
            border: `1px solid ${apiConnected ? "rgba(16,185,129,0.3)" : "rgba(245,158,11,0.3)"}`,
            borderRadius: 20, padding: "4px 12px", fontSize: 12,
          }}>
            <div style={{
              width: 6, height: 6, borderRadius: "50%",
              background: apiConnected ? "#10b981" : "#f59e0b",
            }} />
            {apiConnected ? "API Connected" : "Demo Mode"}
          </div>
        </div>
      </div>

      {/* Tabs */}
      <div style={{ padding: "0 40px", borderBottom: "1px solid rgba(255,255,255,0.07)", display: "flex", gap: 2 }}>
        {[
          { id: "compare", label: "Model Compare" },
          { id: "metrics", label: "Eval Metrics" },
          { id: "pipeline", label: "Pipeline" },
        ].map(tab => (
          <button key={tab.id} onClick={() => setActiveTab(tab.id)} style={{
            background: "none", border: "none", cursor: "pointer",
            padding: "14px 18px",
            fontSize: 14, fontWeight: 500,
            color: activeTab === tab.id ? "#e5e7eb" : "#6b7280",
            borderBottom: activeTab === tab.id ? "2px solid #3b82f6" : "2px solid transparent",
            transition: "all 0.2s",
          }}>
            {tab.label}
          </button>
        ))}
      </div>

      <div style={{ padding: "32px 40px", maxWidth: 1300, margin: "0 auto" }}>

        {/* ── Compare Tab ─────────────────────────────────── */}
        {activeTab === "compare" && (
          <div style={{ animation: "fadeIn 0.3s ease" }}>
            {/* Prompt input */}
            <div style={{
              background: "rgba(255,255,255,0.03)",
              border: "1px solid rgba(255,255,255,0.09)",
              borderRadius: 14,
              padding: 20,
              marginBottom: 24,
            }}>
              <div style={{ fontSize: 12, color: "#6b7280", marginBottom: 10, letterSpacing: "0.08em", textTransform: "uppercase" }}>
                Prompt
              </div>
              <textarea
                value={prompt}
                onChange={e => setPrompt(e.target.value)}
                placeholder="Enter a medical question to compare all three models…"
                rows={3}
                style={{
                  width: "100%", background: "none", border: "none",
                  color: "#e5e7eb", fontSize: 15, lineHeight: 1.6,
                  resize: "vertical", fontFamily: "inherit", boxSizing: "border-box",
                }}
              />
              <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", marginTop: 12 }}>
                <div style={{ display: "flex", gap: 8, flexWrap: "wrap" }}>
                  {SAMPLE_PROMPTS.slice(0, 3).map((p, i) => (
                    <button key={i} onClick={() => setPrompt(p)} style={{
                      background: "rgba(59,130,246,0.08)",
                      border: "1px solid rgba(59,130,246,0.2)",
                      borderRadius: 20, padding: "4px 12px",
                      fontSize: 11, color: "#60a5fa", cursor: "pointer",
                    }}>
                      Sample {i + 1}
                    </button>
                  ))}
                </div>
                <button
                  onClick={handleCompare}
                  disabled={!prompt.trim()}
                  style={{
                    background: prompt.trim() ? "linear-gradient(135deg, #3b82f6, #10b981)" : "#1f2937",
                    border: "none", borderRadius: 10,
                    padding: "10px 24px", fontSize: 14, fontWeight: 600,
                    color: prompt.trim() ? "white" : "#4b5563",
                    cursor: prompt.trim() ? "pointer" : "not-allowed",
                    transition: "all 0.2s",
                  }}
                >
                  Compare All Models →
                </button>
              </div>
            </div>

            {/* 3-column model responses */}
            <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr 1fr", gap: 16 }}>
              {MODELS.map(m => (
                <ModelResponseCard
                  key={m}
                  modelKey={m}
                  response={responses[m]?.response}
                  rewardScore={responses[m]?.reward_score ?? null}
                  loading={!!loading[m]}
                />
              ))}
            </div>
          </div>
        )}

        {/* ── Metrics Tab ─────────────────────────────────── */}
        {activeTab === "metrics" && (
          <div style={{ animation: "fadeIn 0.3s ease" }}>
            <div style={{ marginBottom: 24 }}>
              <h2 style={{ fontSize: 20, fontWeight: 700, margin: 0 }}>Evaluation Results</h2>
              <p style={{ color: "#6b7280", marginTop: 4, fontSize: 14 }}>
                {MOCK_EVAL.win_rate_dpo_vs_sft * 100 | 0}% win rate for DPO over SFT on reward model scoring
              </p>
            </div>

            {/* Win rate banner */}
            <div style={{
              background: "linear-gradient(135deg, rgba(16,185,129,0.1), rgba(59,130,246,0.1))",
              border: "1px solid rgba(16,185,129,0.25)",
              borderRadius: 14,
              padding: "20px 24px",
              marginBottom: 24,
              display: "flex", alignItems: "center", gap: 20,
            }}>
              <div style={{ fontSize: 40 }}>🏆</div>
              <div>
                <div style={{ fontSize: 28, fontWeight: 800, color: "#34d399", fontFamily: "monospace" }}>
                  {(MOCK_EVAL.win_rate_dpo_vs_sft * 100).toFixed(0)}%
                </div>
                <div style={{ color: "#9ca3af", fontSize: 13 }}>DPO Win Rate vs SFT (reward model pairwise scoring)</div>
              </div>
            </div>

            {/* Per-model metrics */}
            {MODELS.map(m => {
              const info = MODEL_INFO[m];
              const data = MOCK_EVAL[m];
              return (
                <div key={m} style={{
                  background: "rgba(255,255,255,0.02)",
                  border: `1px solid rgba(255,255,255,0.07)`,
                  borderRadius: 14,
                  padding: 20,
                  marginBottom: 16,
                  borderLeft: `4px solid ${info.color}`,
                }}>
                  <div style={{ fontWeight: 700, color: info.accent, marginBottom: 14, fontSize: 16 }}>
                    {info.label}
                    <span style={{ fontSize: 12, color: "#6b7280", fontWeight: 400, marginLeft: 8 }}>{info.desc}</span>
                  </div>
                  <div style={{ display: "grid", gridTemplateColumns: "repeat(4, 1fr)", gap: 12 }}>
                    <MetricCard label="Mean Reward" value={data.reward} highlight={m === "dpo"} />
                    <MetricCard label="ROUGE-1" value={data.rouge1} />
                    <MetricCard label="ROUGE-L" value={data.rougeL} />
                    <MetricCard label="Perplexity" value={data.perplexity} unit="↓" />
                  </div>
                  <div style={{ marginTop: 12 }}>
                    <div style={{ fontSize: 10, color: "#6b7280", marginBottom: 4 }}>REWARD DISTRIBUTION</div>
                    <RewardBar score={data.reward} />
                  </div>
                </div>
              );
            })}
          </div>
        )}

        {/* ── Pipeline Tab ─────────────────────────────────── */}
        {activeTab === "pipeline" && (
          <div style={{ animation: "fadeIn 0.3s ease" }}>
            <h2 style={{ fontSize: 20, fontWeight: 700, marginTop: 0 }}>Training Pipeline</h2>
            <div style={{ display: "flex", flexDirection: "column", gap: 16 }}>
              {[
                {
                  step: "01", title: "Supervised Fine-Tuning (SFT)",
                  file: "train/sft_train.py",
                  color: "#3b82f6",
                  details: [
                    "Base: Mistral-7B / LLaMA-3.2",
                    "Dataset: Medical Q&A (medalpaca/medical_meadow_medqa)",
                    "Method: QLoRA (4-bit NF4 + LoRA r=16)",
                    "Epochs: 3 | LR: 2e-4 | Cosine scheduler",
                  ],
                  cmd: "python pipeline.py --stage sft",
                },
                {
                  step: "02", title: "Reward Model Training",
                  file: "train/reward_model_train.py",
                  color: "#8b5cf6",
                  details: [
                    "Base: SFT model + classification head",
                    "Dataset: Anthropic/hh-rlhf (chosen vs rejected pairs)",
                    "Loss: Bradley-Terry (log-sigmoid preference loss)",
                    "Output: Scalar reward score per response",
                  ],
                  cmd: "python pipeline.py --stage reward",
                },
                {
                  step: "03", title: "DPO Alignment (RLHF)",
                  file: "train/dpo_train.py",
                  color: "#10b981",
                  details: [
                    "No PPO required — direct closed-form objective",
                    "β = 0.1 (KL penalty from reference SFT policy)",
                    "Dataset: Anthropic/hh-rlhf preference pairs",
                    "Loss: Sigmoid DPO (Rafailov et al., 2023)",
                  ],
                  cmd: "python pipeline.py --stage dpo",
                },
                {
                  step: "04", title: "Evaluation",
                  file: "eval/evaluate.py",
                  color: "#f59e0b",
                  details: [
                    "Compares: Base vs SFT vs DPO",
                    "Metrics: Reward score, ROUGE-1/L, Perplexity",
                    "Pairwise win rate via reward model",
                    "Saves results to outputs/eval_results/",
                  ],
                  cmd: "python pipeline.py --stage eval",
                },
                {
                  step: "05", title: "API Server",
                  file: "serve/serve.py",
                  color: "#ec4899",
                  details: [
                    "FastAPI on port 8000",
                    "Endpoints: /generate, /compare, /health",
                    "Serves all 3 models simultaneously",
                    "CORS enabled for dashboard",
                  ],
                  cmd: "python pipeline.py --stage serve",
                },
              ].map((s, i) => (
                <div key={i} style={{
                  background: "rgba(255,255,255,0.02)",
                  border: "1px solid rgba(255,255,255,0.07)",
                  borderRadius: 14,
                  padding: 20,
                  display: "flex", gap: 20, alignItems: "flex-start",
                }}>
                  <div style={{
                    width: 44, height: 44, borderRadius: 12,
                    background: `${s.color}22`,
                    border: `1px solid ${s.color}44`,
                    display: "flex", alignItems: "center", justifyContent: "center",
                    fontSize: 13, fontWeight: 700, color: s.color, flexShrink: 0,
                    fontFamily: "monospace",
                  }}>
                    {s.step}
                  </div>
                  <div style={{ flex: 1 }}>
                    <div style={{ fontWeight: 700, fontSize: 16, marginBottom: 4 }}>{s.title}</div>
                    <div style={{ fontSize: 11, color: "#6b7280", marginBottom: 10, fontFamily: "monospace" }}>{s.file}</div>
                    <div style={{ display: "flex", gap: 8, flexWrap: "wrap", marginBottom: 10 }}>
                      {s.details.map((d, j) => (
                        <span key={j} style={{
                          background: "rgba(255,255,255,0.04)",
                          border: "1px solid rgba(255,255,255,0.08)",
                          borderRadius: 6, padding: "3px 8px",
                          fontSize: 12, color: "#9ca3af",
                        }}>{d}</span>
                      ))}
                    </div>
                    <code style={{
                      display: "block",
                      background: "#111827",
                      border: "1px solid rgba(255,255,255,0.07)",
                      borderRadius: 8,
                      padding: "8px 14px",
                      fontSize: 13, color: "#34d399",
                      fontFamily: "monospace",
                    }}>
                      $ {s.cmd}
                    </code>
                  </div>
                </div>
              ))}
            </div>
          </div>
        )}
      </div>
    </div>
  );
}
