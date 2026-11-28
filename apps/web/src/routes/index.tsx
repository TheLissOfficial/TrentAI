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

const GREETING: ChatMessage = {
  role: "assistant",
  content:
    "Bona! I só El Bepi, l'assistente pratico del Trentino. Dimé: còsa te serve? Carte, ufici, bus, o 'n consèj de ogni dì?",
};

const SUGGESTIONS = [
  "Come rinovo la carta d'identità?",
  "Dove trovo l'ufficio APROPOS a Trento?",
  "Come si prende il bus per Rovereto?",
];

const loadName = (): string => {
  try {
    return localStorage.getItem(STORAGE_KEY) ?? "";
  } catch {
    return "";
  }
};

const Chat = ({ appName }: { appName: string }) => {
  const [messages, setMessages] = useState<ChatMessage[]>([GREETING]);
  const [input, setInput] = useState("");
  const [name, setName] = useState("");
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const bottomRef = useRef<HTMLDivElement>(null);

  useEffect(() => {
    setName(loadName());
  }, []);

  useEffect(() => {
    bottomRef.current?.scrollIntoView({ behavior: "smooth" });
  }, [messages, busy]);

  const send = async (text: string) => {
    const content = text.trim();
    if (content === "" || busy) {
      return;
    }

    const history = [...messages, { role: "user" as const, content }];
    setMessages(history);
    setInput("");
    setBusy(true);
    setError(null);

    try {
      const response = await fetch(`${env.VITE_API_URL}/api/bepi/chat`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          name: name.trim() === "" ? undefined : name.trim(),
          messages: history
            .filter((message) => message !== GREETING)
            .map(({ role, content: messageContent }) => ({ role, content: messageContent })),
        }),
      });

      if (!response.ok) {
        const body: unknown = await response.json().catch(() => undefined);
        const detail =
          typeof body === "object" && body !== null && "detail" in body
            ? String((body as { detail: unknown }).detail)
            : "";
        throw new Error(detail === "" ? `El server l'ha respondù ${response.status}.` : detail);
      }

      const data = (await response.json()) as { reply?: string };
      if (typeof data.reply !== "string" || data.reply === "") {
        throw new Error("El Bepi no l'ha dit gnù de bon.");
      }

      setMessages([...history, { role: "assistant", content: data.reply }]);
    } catch (cause) {
      setError(cause instanceof Error ? cause.message : "Còsa no 'l à funzionà. Prova ancò.");
    } finally {
      setBusy(false);
    }
  };

  return (
    <main className="mx-auto flex h-full max-w-2xl flex-col p-4">
      <header className="flex flex-col gap-1 pb-4">
        <h1 className="text-2xl font-semibold">{appName}</h1>
        <p className="text-sm text-neutral-600">
          L'assistente pratico che 'l parla in dialetto trentino: burocrazia, bus, servizi e vita de ogni dì.
        </p>
        <label className="mt-2 flex items-center gap-2 text-sm">
          <span className="text-neutral-600">Come te te cemi?</span>
          <input
            value={name}
            onChange={(event) => {
              setName(event.target.value);
              try {
                localStorage.setItem(STORAGE_KEY, event.target.value);
              } catch {
                // La memor la manda: el nom resta sol per sta session.
              }
            }}
            placeholder="El to nom (opcionàl)"
            className="min-w-0 flex-1 rounded-lg border border-neutral-300 px-2 py-1 text-sm focus:border-neutral-500 focus:outline-none"
          />
        </label>
      </header>

      <div className="flex min-h-0 flex-1 flex-col gap-3 overflow-y-auto rounded-xl bg-neutral-50 p-3">
        {messages.map((message, index) => (
          <div
            key={index}
            className={
              message.role === "user"
                ? "self-end max-w-[85%] rounded-2xl rounded-br-sm bg-neutral-800 px-3 py-2 text-sm text-white"
                : "self-start max-w-[85%] rounded-2xl rounded-bl-sm border border-neutral-200 bg-white px-3 py-2 text-sm"
            }
          >
            {message.content}
          </div>
        ))}
        {busy && (
          <div className="self-start rounded-2xl border border-neutral-200 bg-white px-3 py-2 text-sm text-neutral-500">
            El Bepi 'l pensa…
          </div>
        )}
        {error && (
          <div className="self-center rounded-lg bg-red-50 px-3 py-2 text-sm text-red-700">{error}</div>
        )}
        <div ref={bottomRef} />
      </div>

      {messages.length === 1 && (
        <div className="flex flex-wrap gap-2 pt-3">
          {SUGGESTIONS.map((suggestion) => (
            <button
              key={suggestion}
              type="button"
              onClick={() => void send(suggestion)}
              className="rounded-full border border-neutral-300 bg-white px-3 py-1 text-xs text-neutral-700 hover:border-neutral-500"
            >
              {suggestion}
            </button>
          ))}
        </div>
      )}

      <form
        className="flex gap-2 pt-3"
        onSubmit={(event) => {
          event.preventDefault();
          void send(input);
        }}
      >
        <input
          value={input}
          onChange={(event) => setInput(event.target.value)}
          placeholder="Scriv qui…"
          className="min-w-0 flex-1 rounded-xl border border-neutral-300 px-3 py-2 text-sm focus:border-neutral-500 focus:outline-none"
        />
        <button
          type="submit"
          disabled={busy || input.trim() === ""}
          className="rounded-xl bg-neutral-800 px-4 py-2 text-sm font-medium text-white disabled:opacity-40"
        >
          Manda
        </button>
      </form>
    </main>
  );
};

const STARTER_PATHS = {
  // i18n-exempt: a path
  file: "apps/web/src/routes/index.tsx",
  // i18n-exempt: a path
  directory: "apps/web/src/routes/",
};

/** A contributed starter screen wins, as any capability's screen may; the chat is the plain one. */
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

    if (to !== undefined && to !== "" && to !== "/") {
      // oxlint-disable-next-line typescript/only-throw-error -- TanStack Router's redirect is thrown, by design
      throw redirect({ href: to });
    }
  },
  component: Home,
});
