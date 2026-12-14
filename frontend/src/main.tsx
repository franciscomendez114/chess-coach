import "@fontsource-variable/hanken-grotesk";
import "@fontsource-variable/literata";
import "./styles.css";
import { createRoot } from "react-dom/client";
import { App } from "./App";
import { start } from "./store";

createRoot(document.getElementById("root")!).render(<App />);
void start();
