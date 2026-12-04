// Convert TeX to MathML with Temml, in one batch.
// stdin:  JSON array of {"tex": "...", "display": true|false}
// stdout: JSON array of MathML strings, in the same order.
// A TeX error stops the build, naming the formula.
import temml from "temml";

const chunks = [];
for await (const chunk of process.stdin) chunks.push(chunk);
const items = JSON.parse(Buffer.concat(chunks).toString("utf8"));

const macros = {};
const out = items.map(({ tex, display }) => {
  try {
    return temml.renderToString(tex, {
      displayMode: display,
      throwOnError: true,
      annotate: false,
      macros,
      xml: false,
    });
  } catch (err) {
    console.error(`TeX error in: ${tex}\n${err.message}`);
    process.exit(1);
  }
});
process.stdout.write(JSON.stringify(out));
