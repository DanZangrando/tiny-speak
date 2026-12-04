import type { Metadata } from "next";
import { StepPage } from "@/components/StepPage";

export const metadata: Metadata = { title: "Centroides de los jueces" };

export default function Page() {
  return <StepPage stepId="centroids" />;
}
