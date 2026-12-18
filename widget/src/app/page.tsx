"use client";

import dynamic from "next/dynamic";

const Studio = dynamic(() => import("@/components/studio").then((mod) => mod.Studio), {
  ssr: false,
});

export default function Home() {
  return <Studio />;
}
