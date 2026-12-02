import React, { useState } from "react";
import { Bot, Send, X } from "lucide-react";
import { api } from "../api/client";

interface Message {
  role: "user" | "assistant";
  text: string;
  citations?: string[];
  disclaimer?: string;
}

const SAMPLE_PROMPTS = [
  "Analyze RELIANCE",
  "Compare HDFCBANK vs ICICIBANK",
  "Which stocks have strong relative strength?",
  "Find fundamentally strong Indian stocks",
  "What is the current market regime?",
  "Show portfolio risk",
  "Identify data quality issues",
];

export const AssistantDrawer: React.FC<{ open: boolean; onClose: () => void }> = ({ open, onClose }) => {
  const [input, setInput] = useState("");
  const [loading, setLoading] = useState(false);
  const [messages, setMessages] = useState<Message[]>([
    {
      role: "assistant",
      text: "Ask me about any tracked NSE stock, peer comparison, fundamental/ROCE screens, relative strength, portfolio risk, ML model estimates, or data quality. All answers cite real local platform data.",
    },
  ]);

  if (!open) return null;

  const sendQuery = async (q: string) => {
    const trimmed = q.trim();
    if (!trimmed || loading) return;
    setMessages((prev) => [...prev, { role: "user", text: trimmed }]);
    setInput("");
    setLoading(true);
    try {
      const res = await api.askAssistant(trimmed);
      setMessages((prev) => [
        ...prev,
        {
          role: "assistant",
          text: res.answer_markdown,
          citations: res.citations,
          disclaimer: res.disclaimer,
        },
      ]);
    } catch (e: any) {
      setMessages((prev) => [
        ...prev,
        { role: "assistant", text: `Error querying assistant: ${e?.message || "Unknown error"}` },
      ]);
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="fixed inset-y-0 right-0 z-50 flex w-full max-w-md flex-col border-l border-slate-200 bg-white shadow-2xl dark:border-slate-800 dark:bg-slate-950">
      <div className="flex items-center justify-between border-b border-slate-200 px-4 py-3 dark:border-slate-800">
        <div className="flex items-center gap-2">
          <Bot className="h-5 w-5 text-indigo-500" />
          <div>
            <div className="text-sm font-semibold">BharatStock AI Assistant</div>
            <div className="text-[11px] text-slate-500">Evidence-grounded local research</div>
          </div>
        </div>
        <button
          onClick={onClose}
          className="rounded-lg p-1.5 text-slate-500 hover:bg-slate-100 dark:hover:bg-slate-800"
        >
          <X className="h-4 w-4" />
        </button>
      </div>

      <div className="flex flex-wrap gap-1.5 border-b border-slate-200 px-3 py-2 dark:border-slate-800">
        {SAMPLE_PROMPTS.map((p) => (
          <button
            key={p}
            onClick={() => sendQuery(p)}
            className="rounded-full border border-slate-200 bg-slate-50 px-2.5 py-1 text-[11px] text-slate-600 hover:border-indigo-400 hover:text-indigo-500 dark:border-slate-700 dark:bg-slate-900 dark:text-slate-300"
          >
            {p}
          </button>
        ))}
      </div>

      <div className="flex-1 space-y-3 overflow-y-auto p-4 text-xs">
        {messages.map((m, i) => (
          <div
            key={i}
            className={`rounded-xl p-3 ${
              m.role === "user"
                ? "ml-8 bg-indigo-600 text-white"
                : "mr-4 border border-slate-200 bg-slate-50 text-slate-800 dark:border-slate-800 dark:bg-slate-900 dark:text-slate-200"
            }`}
          >
            <div className="whitespace-pre-wrap leading-relaxed font-sans">{m.text}</div>
            {m.citations && m.citations.length > 0 && (
              <div className="mt-2 border-t border-slate-200/70 pt-1.5 text-[10px] text-slate-500 dark:border-slate-700 dark:text-slate-400">
                Sources: {m.citations.join(" • ")}
              </div>
            )}
            {m.disclaimer && (
              <div className="mt-1 text-[10px] italic text-slate-400">{m.disclaimer}</div>
            )}
          </div>
        ))}
        {loading && <div className="text-xs text-slate-400">Querying local DuckDB & SQLite...</div>}
      </div>

      <form
        onSubmit={(e) => {
          e.preventDefault();
          sendQuery(input);
        }}
        className="flex items-center gap-2 border-t border-slate-200 p-3 dark:border-slate-800"
      >
        <input
          value={input}
          onChange={(e) => setInput(e.target.value)}
          placeholder="Ask about a stock, sector, risk, or model..."
          className="flex-1 rounded-lg border border-slate-300 bg-white px-3 py-2 text-xs outline-none focus:border-indigo-500 dark:border-slate-700 dark:bg-slate-900"
        />
        <button
          type="submit"
          disabled={loading}
          className="rounded-lg bg-indigo-600 p-2 text-white hover:bg-indigo-500 disabled:opacity-50"
        >
          <Send className="h-4 w-4" />
        </button>
      </form>
    </div>
  );
};
