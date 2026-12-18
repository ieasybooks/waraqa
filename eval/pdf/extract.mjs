import { readFileSync } from "node:fs";
import { getDocument } from "pdfjs-dist/legacy/build/pdf.mjs";

const task = getDocument({
  data: new Uint8Array(readFileSync(process.argv[2])),
  verbosity: 0,
  disableFontFace: true,
  useSystemFonts: false,
});
const pdf = await task.promise;
const pages = [];
for (let i = 1; i <= pdf.numPages; i++) {
  const page = await pdf.getPage(i);
  const { items } = await page.getTextContent();
  pages.push(items.map(item => item.str + (item.hasEOL ? "\n" : "")).join(""));
  page.cleanup();
}
console.log(JSON.stringify(pages));
await task.destroy();
