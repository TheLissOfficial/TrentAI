import { createFileRoute, redirect } from "@tanstack/react-router";
import { useEffect, useRef, useState } from "react";
import type { ReactNode } from "react";

import { useAppName } from "../app-name";
import { env } from "../env";
import { useRootScreens } from "../root-screens";
import type { StarterScreenProps } from "../root-screens";

interface ChatMessage {
  role: "user" | "assistant";
  content: string;
}

const STORAGE_KEY = "bepi-nom";
const CONVERSATION_KEY = "bepi-conversation";
type ConversationAccess = { id: string; access_token: string };
const GREETING: ChatMessage = {
  role: "assistant",
  content: "Bona! I só El Bepi. Dimme cossa te serve: te dago na man con la vita de tuti i dì, i servizi o el Trentin.",
};
const SUGGESTIONS = [
  "Come rinovo la carta d'identità?",
  "Come funziona el trasporto pubblico?",
  "Cossa vol dir 'magari' en trentin?",
];

const loadName = (): string => {
  try { return localStorage.getItem(STORAGE_KEY) ?? ""; } catch { return ""; }
};

const renderMessage = (content: string): ReactNode[] => {
  const segments = content.split(/```([\s\S]*?)```/g);
  return segments.map((segment, index) => {
    if (index % 2 === 1) {
      const firstNewline = segment.indexOf("\n");
      const language = firstNewline >= 0 ? segment.slice(0, firstNewline).trim() : "";
      const source = firstNewline >= 0 ? segment.slice(firstNewline + 1) : segment;
      return (
        <pre className="code-block" key={index}>
          <div className="code-block-head"><span>{language || "CODE"}</span><span>EL BEPI</span></div>
          <code>{source}</code>
        </pre>
      );
    }
    return <span className="message-text" key={index}>{segment}</span>;
  });
};

const Chat = ({ appName }: { appName: string }) => {
  const [messages, setMessages] = useState<ChatMessage[]>([GREETING]);
  const [input, setInput] = useState("");
  const [name, setName] = useState("");
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [conversation, setConversation] = useState<ConversationAccess | null>(null);
  const bottomRef = useRef<HTMLDivElement>(null);

  const createConversation = async (): Promise<ConversationAccess> => {
    const response = await fetch(env.VITE_API_URL + "/api/bepi/conversations", { method: "POST" });
    if (!response.ok) throw new Error("No son riussì a crear na conversazion.");
    const created = (await response.json()) as ConversationAccess;
    setConversation(created);
    try { localStorage.setItem(CONVERSATION_KEY, JSON.stringify(created)); } catch { /* session only */ }
    return created;
  };

  useEffect(() => {
    setName(loadName());
    const initialize = async () => {
      try {
        const saved = localStorage.getItem(CONVERSATION_KEY);
        if (saved) {
          const access = JSON.parse(saved) as ConversationAccess;
          const response = await fetch(env.VITE_API_URL + "/api/bepi/conversations/" + access.id, {
            headers: { "X-Conversation-Token": access.access_token },
          });
          if (response.ok) {
            const data = (await response.json()) as { messages?: ChatMessage[] };
            setConversation(access);
            if (data.messages?.length) setMessages([GREETING, ...data.messages]);
            return;
          }
        }
        await createConversation();
      } catch {
        setError("La memoria persistente no l'è disponibile: la chat la resta temporanea.");
      }
    };
    void initialize();
  }, []);
  useEffect(() => { bottomRef.current?.scrollIntoView({ behavior: "smooth" }); }, [messages, busy]);

  const startNewChat = async () => {
    setMessages([GREETING]);
    setInput("");
    setError(null);
    try { await createConversation(); }
    catch { setError("No son riussì a crear na nova conversazion."); }
  };

  const send = async (text: string) => {
    const content = text.trim();
    if (!content || busy) return;
    const history = [...messages, { role: "user" as const, content }];
    setMessages(history);
    setInput("");
    setBusy(true);
    setError(null);
    try {
      const activeConversation = conversation ?? await createConversation();
      const response = await fetch(`${env.VITE_API_URL}/api/bepi/chat`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          name: name.trim() || undefined,
          conversation_id: activeConversation.id,
          conversation_token: activeConversation.access_token,
          messages: history.filter((message) => message !== GREETING)
            .map(({ role, content: messageContent }) => ({ role, content: messageContent })),
        }),
      });
      if (!response.ok) {
        const body: unknown = await response.json().catch(() => undefined);
        const detail = typeof body === "object" && body !== null && "detail" in body
          ? String((body as { detail: unknown }).detail) : "";
        throw new Error(detail || `El server l'ha respondù ${response.status}.`);
      }
      const data = (await response.json()) as { reply?: string };
      if (typeof data.reply !== "string" || !data.reply) throw new Error("El Bepi no l'ha dit gnù de bon.");
      setMessages([...history, { role: "assistant", content: data.reply }]);
    } catch (cause) {
      setError(cause instanceof Error ? cause.message : "Còsa no 'l à funzionà. Prova ancò.");
    } finally { setBusy(false); }
  };

  return (
    <main className="bepi-shell">
      <aside className="bepi-sidebar">
        <div className="brand-lockup">
          <div className="brand-mark">B</div>
          <div><strong>El Bepi</strong><span>Virtuale · Trentino</span></div>
        </div>
        <button className="new-chat-button" type="button" onClick={startNewChat}>
          <span>＋</span> Nova conversazion
        </button>
        <div className="sidebar-rule" />
        <p className="eyebrow">EL TO ASSISTENTE</p>
        <h2>Parlem en trentin.</h2>
        <p className="sidebar-copy">Na man per orientarte tra servizi, parole, trasporti e robe de tuti i dì.</p>
        <div className="sidebar-note"><span className="status-dot" /> Pront a darte na man</div>
        <div className="sidebar-bottom">FAT EN TRENTIN, CON CURA.</div>
      </aside>

      <section className="bepi-main">
        <header className="chat-topbar">
          <div className="topbar-title"><p className="eyebrow">CONVERSAZION</p><h1>{appName}</h1></div>
          <label className="name-field"><span>Come te te cemi?</span>
            <input value={name} onChange={(event) => {
              setName(event.target.value);
              try { localStorage.setItem(STORAGE_KEY, event.target.value); } catch { /* session only */ }
            }} placeholder="El to nom" />
          </label>
        </header>

        <div className="chat-stage">
          <div className="chat-feed">
            {messages.map((message, index) => (
              <div key={index} className={`message-row ${message.role}`}>
                {message.role === "assistant" && <div className="avatar">B</div>}
                <div className="message-stack">
                  <div className="message-bubble">{renderMessage(message.content)}</div>
                  {message.role === "assistant" && index > 0 && (
                    <button className="message-copy" type="button" onClick={() => {
                      void navigator.clipboard?.writeText(message.content);
                    }}>Copia risposta</button>
                  )}
                </div>
              </div>
            ))}
            {busy && <div className="message-row assistant"><div className="avatar">B</div><div className="message-bubble pending">El Bepi 'l pensa…</div></div>}
            {error && <div className="error-message">{error}</div>}
            {messages.length === 1 && <div className="suggestions">
              <p>PROVA A DOMANDARME</p>
              {SUGGESTIONS.map((suggestion) => <button key={suggestion} type="button" onClick={() => void send(suggestion)}>{suggestion}<span>↗</span></button>)}
            </div>}
            <div ref={bottomRef} />
          </div>
        </div>

        <form className="composer" onSubmit={(event) => { event.preventDefault(); void send(input); }}>
          <textarea
            value={input}
            onChange={(event) => setInput(event.target.value)}
            onKeyDown={(event) => {
              if (event.key === "Enter" && (event.ctrlKey || event.metaKey)) {
                event.preventDefault();
                void send(input);
              }
            }}
            placeholder="Scriv la to domanda… (Ctrl + Enter par mandarla)"
            aria-label="La to domanda"
            rows={1}
          />
          <button type="submit" disabled={busy || !input.trim()} aria-label="Manda messaggio">↑</button>
        </form>
        <p className="privacy-note">Le conversazion le vien gestide dal servizi AI configurà dal proprietari del sito.</p>
      </section>
    </main>
  );
};

const STARTER_PATHS = {
  file: "apps/web/src/routes/index.tsx",
  directory: "apps/web/src/routes/",
};

const Home = () => {
  const appName = useAppName();
  const { screens, texts } = useRootScreens();
  const Starter = screens.Starter;
  if (Starter !== undefined) {
    const Screen: (props: StarterScreenProps) => ReactNode = Starter;
    return <Screen texts={texts} appName={appName} paths={STARTER_PATHS} />;
  }
  return <Chat appName={appName} />;
};

export const Route = createFileRoute("/")({
  beforeLoad: ({ context }) => {
    const to = context.landingPath();
    if (to !== undefined && to !== "" && to !== "/") throw redirect({ href: to });
  },
  component: Home,
});
