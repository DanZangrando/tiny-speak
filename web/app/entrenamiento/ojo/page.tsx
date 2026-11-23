import type { Metadata } from "next";
import { StepPage } from "@/components/StepPage";

export const metadata: Metadata = { title: "TinyEyes" };

export default function Page() {
  return <StepPage stepId="train_eyes" />;
}
