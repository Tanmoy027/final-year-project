import { Scale } from "lucide-react";

export function LogoMark({ className = "size-8" }: { className?: string }) {
  return (
    <div className={`${className} flex shrink-0 items-center justify-center rounded-lg bg-brand-700 text-white`}>
      <Scale className="size-[60%]" strokeWidth={2} />
    </div>
  );
}

export function Logo() {
  return (
    <div className="flex items-center gap-2.5">
      <LogoMark />
      <span className="text-[15px] font-semibold tracking-tight">BDLegalRAG</span>
    </div>
  );
}
