// Bundles src/main.ts into dist/page.js, which vp9e-cli embeds and serves; the bundle is
// committed, so building vp9e needs no Node. Run after changing anything under src/.
import * as esbuild from 'esbuild'

await esbuild.build({
  entryPoints: ['src/main.ts'],
  bundle: true,
  format: 'esm',
  target: 'es2022',
  charset: 'ascii',
  legalComments: 'none',
  outfile: 'dist/page.js',
  logLevel: 'info',
})
