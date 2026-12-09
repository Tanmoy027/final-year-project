import { useState, type FormEvent } from "react";
import { Link } from "react-router-dom";
import { Loader2, ShieldCheck, BookOpenCheck, Languages } from "lucide-react";
import { api } from "../api";
import { useApp } from "../context";
import { LogoMark } from "../components/Logo";

export default function AuthPage({ mode }: { mode: "login" | "register" }) {
  const { t, signIn, lang, setLang } = useApp();
  const [email, setEmail] = useState("");
  const [name, setName] = useState("");
  const [password, setPassword] = useState("");
  const [error, setError] = useState("");
  const [busy, setBusy] = useState(false);
  const isRegister = mode === "register";

  const submit = async (e: FormEvent) => {
    e.preventDefault();
    setError("");
    setBusy(true);
    try {
      const res = isRegister ? await api.register(email, name, password) : await api.login(email, password);
      signIn(res.token, res.user);
    } catch (err) {
      setError((err as Error).message);
    } finally {
      setBusy(false);
    }
  };

  const input =
    "w-full rounded-lg border border-zinc-300 bg-white px-3 py-2 text-sm outline-none focus:border-brand-500 focus:ring-2 focus:ring-brand-500/30 dark:border-zinc-700 dark:bg-zinc-900";

  return (
    <div className="flex min-h-full">
      <div className="hidden w-[44%] flex-col justify-between bg-brand-800 p-10 text-white lg:flex">
        <div className="flex items-center gap-2.5">
          <LogoMark className="size-9 bg-white/15" />
          <span className="text-lg font-semibold">BDLegalRAG</span>
        </div>
        <div className="space-y-8">
          <h1 className="text-3xl font-semibold leading-tight">{t.appTagline}</h1>
          <ul className="space-y-5 text-[15px] text-emerald-50/90">
            <li className="flex gap-3">
              <BookOpenCheck className="mt-0.5 size-5 shrink-0" />
              <span>Every claim is linked to the exact section of the Act it comes from.</span>
            </li>
            <li className="flex gap-3">
              <ShieldCheck className="mt-0.5 size-5 shrink-0" />
              <span>A verifier checks each answer, and the system declines rather than guesses.</span>
            </li>
            <li className="flex gap-3">
              <Languages className="mt-0.5 size-5 shrink-0" />
              <span>Ask in Bangla or English. বাংলা বা ইংরেজিতে প্রশ্ন করুন।</span>
            </li>
          </ul>
        </div>
        <p className="text-xs text-emerald-100/70">{t.disclaimer}</p>
      </div>

      <div className="flex flex-1 flex-col">
        <div className="flex justify-end p-4">
          <button
            onClick={() => setLang(lang === "en" ? "bn" : "en")}
            className="rounded-md px-2.5 py-1 text-sm text-zinc-600 hover:bg-zinc-100 dark:text-zinc-400 dark:hover:bg-zinc-800"
          >
            {lang === "en" ? "বাংলা" : "English"}
          </button>
        </div>
        <div className="flex flex-1 items-center justify-center px-6 pb-16">
          <form onSubmit={submit} className="w-full max-w-sm space-y-4">
            <div className="mb-6 flex flex-col items-center gap-3 lg:hidden">
              <LogoMark className="size-11" />
              <span className="text-lg font-semibold">BDLegalRAG</span>
            </div>
            <h2 className="text-2xl font-semibold">{isRegister ? t.createAccount : t.signIn}</h2>
            {isRegister && (
              <label className="block space-y-1.5">
                <span className="text-sm font-medium">{t.name}</span>
                <input className={input} value={name} onChange={(e) => setName(e.target.value)} required autoComplete="name" />
              </label>
            )}
            <label className="block space-y-1.5">
              <span className="text-sm font-medium">{t.email}</span>
              <input
                className={input}
                type="email"
                value={email}
                onChange={(e) => setEmail(e.target.value)}
                required
                autoComplete="email"
              />
            </label>
            <label className="block space-y-1.5">
              <span className="text-sm font-medium">{t.password}</span>
              <input
                className={input}
                type="password"
                value={password}
                onChange={(e) => setPassword(e.target.value)}
                required
                minLength={isRegister ? 8 : undefined}
                autoComplete={isRegister ? "new-password" : "current-password"}
              />
              {isRegister && <span className="text-xs text-zinc-500">{t.passwordHint}</span>}
            </label>
            {error && (
              <div className="rounded-lg bg-red-50 px-3 py-2 text-sm text-red-700 dark:bg-red-950/40 dark:text-red-300">
                {error}
              </div>
            )}
            <button
              disabled={busy}
              className="flex w-full items-center justify-center gap-2 rounded-lg bg-brand-700 px-3 py-2.5 text-sm font-medium text-white hover:bg-brand-800 disabled:opacity-60"
            >
              {busy && <Loader2 className="size-4 animate-spin" />}
              {isRegister ? t.createAccount : t.signIn}
            </button>
            <p className="text-center text-sm text-zinc-600 dark:text-zinc-400">
              {isRegister ? t.haveAccount : t.noAccount}{" "}
              <Link to={isRegister ? "/login" : "/register"} className="font-medium text-brand-700 hover:underline dark:text-brand-500">
                {isRegister ? t.signIn : t.createAccount}
              </Link>
            </p>
          </form>
        </div>
      </div>
    </div>
  );
}
