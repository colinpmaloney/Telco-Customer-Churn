import type { NextConfig } from "next";

// Fully static: every number is computed at build time or in the browser.
const nextConfig: NextConfig = {
  output: "export",
};

export default nextConfig;
