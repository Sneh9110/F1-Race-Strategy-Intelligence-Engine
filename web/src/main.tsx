import { createRoot } from 'react-dom/client'
import { BrowserRouter, MemoryRouter, NavLink, Route, Routes, useLocation } from 'react-router-dom'
import { useEffect } from 'react'
import '@fontsource-variable/mona-sans'
import './style.css'
import { Mark } from './ui/Logo'
import Cockpit from './pages/Cockpit'
import Circuits from './pages/Circuits'
import Scorecard from './pages/Scorecard'
import About from './pages/About'

function Shell() {
  const { pathname } = useLocation()
  useEffect(() => { window.scrollTo(0, 0) }, [pathname])
  return (
    <>
      <a className="skip" href="#main">Skip to content</a>
      <header className="top">
        <NavLink to="/" className="mark" aria-label="Home">
          <Mark /><span>F1 Race Strategy <i>Intelligence Engine</i></span>
        </NavLink>
        <nav aria-label="Main">
          <NavLink to="/" end>Race</NavLink>
          <NavLink to="/circuits">Circuits</NavLink>
          <NavLink to="/results">Results</NavLink>
          <NavLink to="/how">Method</NavLink>
        </nav>
      </header>
      <main id="main">
        <Routes>
          <Route path="/" element={<Cockpit />} />
          <Route path="/circuits" element={<Circuits />} />
          <Route path="/results" element={<Scorecard />} />
          <Route path="/how" element={<About />} />
          <Route path="*" element={<div className="page"><h1>That page isn't here</h1><p>Pick a page from the menu above.</p></div>} />
        </Routes>
      </main>
      <footer>
        <p><b>Built by <a href="https://github.com/Sneh9110">Sneh Brahmbhatt</a> on public timing data.</b> An independent project, not connected to Formula 1, the FIA or any team.</p>
      </footer>
    </>
  )
}

// The preview build is served from a sub-path, so it keeps the page in memory
const Router = import.meta.env.MODE === 'preview' ? MemoryRouter : BrowserRouter
createRoot(document.getElementById('root')!).render(<Router><Shell /></Router>)
