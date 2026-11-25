/// <reference types="vite/client" />

declare module '*.dctl?raw' {
  const src: string;
  export default src;
}

declare module '*.wasm?url' {
  const url: string;
  export default url;
}
