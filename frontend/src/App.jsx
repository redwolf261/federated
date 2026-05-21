import { BrowserRouter, Routes, Route } from 'react-router-dom';
import Navbar      from './components/layout/Navbar';
import Footer      from './components/layout/Footer';
import Landing     from './pages/Landing';
import Results     from './pages/Results';
import Mechanisms  from './pages/Mechanisms';
import About       from './pages/About';

export default function App() {
  return (
    <BrowserRouter>
      <Navbar />
      <Routes>
        <Route path="/"            element={<Landing />}    />
        <Route path="/results"     element={<Results />}    />
        <Route path="/mechanisms"  element={<Mechanisms />} />
        {/* legacy alias — keep /architecture working */}
        <Route path="/architecture" element={<Mechanisms />} />
        <Route path="/about"       element={<About />}      />
        <Route path="*" element={
          <div style={{ textAlign: 'center', padding: '120px 0' }}>
            <h2 style={{ color: 'var(--text-muted)' }}>404 — Page not found</h2>
          </div>
        } />
      </Routes>
      <Footer />
    </BrowserRouter>
  );
}
