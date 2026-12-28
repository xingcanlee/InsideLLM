// Share a single ephemeral port across workers, including concurrent local runs.
export default async function setup() {
  if (process.env.APP_URL) return
  const { preview } = await import("vite")
  const server = await preview({ preview: { host: "127.0.0.1", port: 0, open: false } })
  process.env.APP_URL = server.resolvedUrls.local[0]
  return () => server.close()
}
