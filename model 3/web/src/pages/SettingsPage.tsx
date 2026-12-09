import { useState, type FormEvent } from "react";
import { Link } from "react-router-dom";
import { ArrowLeft, Check, Monitor, Moon, Sun } from "lucide-react";
import { api } from "../api";
import { useApp, type Theme } from "../context";
import type { UiLang } from "../i18n";

export default function SettingsPage() {
  const { t, user, setUser, theme, setTheme, lang, setLang, signOut } = useApp();
  const [name, setName] = useState(user?.name ?? "");
  const [saved, setSaved] = useState(false);

  const saveName = async (e: FormEvent) => {
    e.preventDefault();
    if (!name.trim()) return;
    setUser(await api.updateMe({ name: name.trim() }));
    setSaved(true);
    setTimeout(() => setSaved(false), 1500);
  };

  const themes: { value: Theme; label: string; icon: typeof Sun }[] = [
    { value: "light", label: t.themeLight, icon: Sun },
    { value: "dark", label: t.themeDark, icon: Moon },
    { value: "system", label: t.themeSystem, icon: Monitor },
  ];
  const langs: { value: UiLang; label: string }[] = [
    { value: "en", label: "English" },
    { value: "bn", label: "বাংলা" },
  ];
  const segment = (active: boolean) =>
    `flex items-center gap-1.5 rounded-md px-3 py-1.5 text-sm ${
      active ? "bg-white font-medium shadow-sm dark:bg-zinc-700" : "text-zinc-600 dark:text-zinc-400"
    }`;

  return (
    <div className="scrollbar-thin flex-1 overflow-y-auto">
      <div className="mx-auto max-w-2xl space-y-8 px-4 py-8">
        <Link to="/" className="inline-flex items-center gap-1.5 text-sm text-zinc-500 hover:text-zinc-900 dark:hover:text-zinc-100">
          <ArrowLeft className="size-4" /> {t.back}
        </Link>
        <h1 className="text-2xl font-semibold">{t.settingsTitle}</h1>

        <section className="space-y-3">
          <h2 className="text-sm font-semibold uppercase tracking-wide text-zinc-500">{t.profile}</h2>
          <form onSubmit={saveName} className="space-y-3 rounded-xl border border-zinc-200 p-4 dark:border-zinc-800">
            <div className="text-sm text-zinc-500">{user?.email}</div>
            <label className="block space-y-1.5">
              <span className="text-sm font-medium">{t.name}</span>
              <div className="flex gap-2">
                <input
                  value={name}
                  maxLength={80}
                  onChange={(e) => setName(e.target.value)}
                  className="flex-1 rounded-lg border border-zinc-300 bg-white px-3 py-2 text-sm outline-none focus:border-brand-500 focus:ring-2 focus:ring-brand-500/30 dark:border-zinc-700 dark:bg-zinc-900"
                />
                <button className="inline-flex items-center gap-1.5 rounded-lg bg-brand-700 px-3 py-2 text-sm font-medium text-white hover:bg-brand-800">
                  {saved && <Check className="size-4" />} {t.save}
                </button>
              </div>
            </label>
          </form>
        </section>

        <section className="space-y-3">
          <h2 className="text-sm font-semibold uppercase tracking-wide text-zinc-500">{t.appearance}</h2>
          <div className="space-y-4 rounded-xl border border-zinc-200 p-4 dark:border-zinc-800">
            <div className="flex flex-wrap items-center justify-between gap-3">
              <span className="text-sm font-medium">{t.theme}</span>
              <div className="inline-flex rounded-lg bg-zinc-100 p-0.5 dark:bg-zinc-800">
                {themes.map((th) => (
                  <button key={th.value} onClick={() => setTheme(th.value)} className={segment(theme === th.value)}>
                    <th.icon className="size-3.5" /> {th.label}
                  </button>
                ))}
              </div>
            </div>
            <div className="flex flex-wrap items-center justify-between gap-3">
              <span className="text-sm font-medium">{t.language}</span>
              <div className="inline-flex rounded-lg bg-zinc-100 p-0.5 dark:bg-zinc-800">
                {langs.map((l) => (
                  <button key={l.value} onClick={() => setLang(l.value)} className={segment(lang === l.value)}>
                    {l.label}
                  </button>
                ))}
              </div>
            </div>
          </div>
        </section>

        <section className="space-y-3">
          <h2 className="text-sm font-semibold uppercase tracking-wide text-zinc-500">{t.memory}</h2>
          <Link
            to="/memory"
            className="block rounded-xl border border-zinc-200 p-4 text-sm hover:bg-zinc-50 dark:border-zinc-800 dark:hover:bg-zinc-900"
          >
            {t.memoryIntro}
          </Link>
        </section>

        <button onClick={signOut} className="text-sm font-medium text-red-600 hover:underline dark:text-red-400">
          {t.signOut}
        </button>
      </div>
    </div>
  );
}
