import { createContext, useCallback, useContext, useEffect, useMemo, useState, type ReactNode } from "react";
import { api, setUnauthorizedHandler, tokenStore } from "./api";
import { dictionaries, type Dict, type UiLang } from "./i18n";
import type { User } from "./types";

export type Theme = "light" | "dark" | "system";

interface AppContextValue {
  user: User | null;
  loadingUser: boolean;
  signIn: (token: string, user: User) => void;
  signOut: () => void;
  setUser: (u: User) => void;
  lang: UiLang;
  setLang: (l: UiLang) => void;
  t: Dict;
  theme: Theme;
  setTheme: (t: Theme) => void;
}

const AppContext = createContext<AppContextValue | null>(null);

function applyTheme(theme: Theme) {
  const dark =
    theme === "dark" || (theme === "system" && window.matchMedia("(prefers-color-scheme: dark)").matches);
  document.documentElement.classList.toggle("dark", dark);
}

export function AppProvider({ children }: { children: ReactNode }) {
  const [user, setUser] = useState<User | null>(null);
  const [loadingUser, setLoadingUser] = useState(true);
  const [lang, setLangState] = useState<UiLang>(() => (localStorage.getItem("bdlegal_lang") as UiLang) || "en");
  const [theme, setThemeState] = useState<Theme>(() => (localStorage.getItem("bdlegal_theme") as Theme) || "system");

  const signOut = useCallback(() => {
    tokenStore.clear();
    setUser(null);
  }, []);

  useEffect(() => {
    setUnauthorizedHandler(signOut);
    if (!tokenStore.get()) {
      setLoadingUser(false);
      return;
    }
    api
      .me()
      .then(setUser)
      .catch(() => tokenStore.clear())
      .finally(() => setLoadingUser(false));
  }, [signOut]);

  useEffect(() => {
    applyTheme(theme);
    if (theme !== "system") return;
    const mq = window.matchMedia("(prefers-color-scheme: dark)");
    const listener = () => applyTheme("system");
    mq.addEventListener("change", listener);
    return () => mq.removeEventListener("change", listener);
  }, [theme]);

  useEffect(() => {
    document.documentElement.lang = lang;
  }, [lang]);

  const value = useMemo<AppContextValue>(
    () => ({
      user,
      loadingUser,
      signIn: (token, u) => {
        tokenStore.set(token);
        setUser(u);
      },
      signOut,
      setUser,
      lang,
      setLang: (l) => {
        localStorage.setItem("bdlegal_lang", l);
        setLangState(l);
      },
      t: dictionaries[lang],
      theme,
      setTheme: (th) => {
        localStorage.setItem("bdlegal_theme", th);
        setThemeState(th);
      },
    }),
    [user, loadingUser, signOut, lang, theme],
  );

  return <AppContext.Provider value={value}>{children}</AppContext.Provider>;
}

export function useApp(): AppContextValue {
  const ctx = useContext(AppContext);
  if (!ctx) throw new Error("useApp must be used inside AppProvider");
  return ctx;
}
